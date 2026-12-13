// Standard CG using cuBLAS vectors and either dense cuBLAS or CSR cuSPARSE matvec.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusparse.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA(call) do { auto s=(call); if(s!=cudaSuccess) throw std::runtime_error(std::string(#call)+": "+cudaGetErrorString(s)); } while(0)
#define BLAS(call) do { auto s=(call); if(s!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(#call)+" status "+std::to_string(int(s))); } while(0)
#define SPARSE(call) do { auto s=(call); if(s!=CUSPARSE_STATUS_SUCCESS) throw std::runtime_error(std::string(#call)+" status "+std::to_string(int(s))); } while(0)

using Clock=std::chrono::steady_clock;
double elapsed(Clock::time_point start) { return std::chrono::duration<double,std::milli>(Clock::now()-start).count(); }
double quantile(std::vector<double> x,double q) {
    std::sort(x.begin(),x.end());double k=q*(x.size()-1);size_t i=size_t(k);
    return x[i]+(k-i)*(x[std::min(i+1,x.size()-1)]-x[i]);
}
std::string joined(const std::vector<double>& values) {
    std::string s;for(double v:values){if(!s.empty())s+=';';s+=std::to_string(v);}return s;
}

struct Problem {
    int n,N;std::vector<int> row,col;std::vector<double> val,b,exact;
    Problem(int expected_n,const std::string& file) : n(expected_n),N(0) {
        static_assert(sizeof(int)==4,"snapshot uses 32-bit integers");
        std::ifstream input(file,std::ios::binary);
        int stored_n=0,nnz=0;
        input.read(reinterpret_cast<char*>(&stored_n),4);
        input.read(reinterpret_cast<char*>(&N),4);
        input.read(reinterpret_cast<char*>(&nnz),4);
        if(stored_n!=n || N!=(n-2)*(n-2) || nnz<=0)throw std::runtime_error("invalid streamfunction snapshot header");
        row.resize(N+1);col.resize(nnz);val.resize(nnz);b.resize(N);exact.resize(N);
        input.read(reinterpret_cast<char*>(row.data()),size_t(N+1)*4);
        input.read(reinterpret_cast<char*>(col.data()),size_t(nnz)*4);
        input.read(reinterpret_cast<char*>(val.data()),size_t(nnz)*8);
        input.read(reinterpret_cast<char*>(b.data()),size_t(N)*8);
        input.read(reinterpret_cast<char*>(exact.data()),size_t(N)*8);
        if(!input || row[0]!=0 || row[N]!=nnz)throw std::runtime_error("invalid streamfunction snapshot data");
    }
};

struct GpuProblem {
    const Problem& host;bool dense;int N;
    cublasHandle_t blas;cusparseHandle_t sp;
    cusparseSpMatDescr_t matrix=nullptr;cusparseDnVecDescr_t vecP=nullptr,vecAP=nullptr;
    int *dr=nullptr,*dc=nullptr;double *da=nullptr,*dx=nullptr,*db=nullptr,*r=nullptr,*p=nullptr,*ap=nullptr;
    void* workspace=nullptr;size_t bufferBytes=0;double setup_ms;
    GpuProblem(const Problem& h,bool dense_) : host(h),dense(dense_),N(h.N) {
        auto start=Clock::now();BLAS(cublasCreate(&blas));SPARSE(cusparseCreate(&sp));
        for(double** ptr:{&dx,&db,&r,&p,&ap})CUDA(cudaMalloc(reinterpret_cast<void**>(ptr),size_t(N)*8));
        CUDA(cudaMemcpy(db,h.b.data(),size_t(N)*8,cudaMemcpyHostToDevice));
        CUDA(cudaMemcpy(p,db,size_t(N)*8,cudaMemcpyDeviceToDevice));
        if(dense){
            std::vector<double> a(size_t(N)*N,0.);
            for(int i=0;i<N;++i)for(int k=h.row[i];k<h.row[i+1];++k)a[size_t(h.col[k])*N+i]=h.val[k];
            CUDA(cudaMalloc(reinterpret_cast<void**>(&da),a.size()*8));
            CUDA(cudaMemcpy(da,a.data(),a.size()*8,cudaMemcpyHostToDevice));
        }else{
            CUDA(cudaMalloc(reinterpret_cast<void**>(&dr),h.row.size()*sizeof(int)));
            CUDA(cudaMalloc(reinterpret_cast<void**>(&dc),h.col.size()*sizeof(int)));
            CUDA(cudaMalloc(reinterpret_cast<void**>(&da),h.val.size()*8));
            CUDA(cudaMemcpy(dr,h.row.data(),h.row.size()*sizeof(int),cudaMemcpyHostToDevice));
            CUDA(cudaMemcpy(dc,h.col.data(),h.col.size()*sizeof(int),cudaMemcpyHostToDevice));
            CUDA(cudaMemcpy(da,h.val.data(),h.val.size()*8,cudaMemcpyHostToDevice));
            SPARSE(cusparseCreateCsr(&matrix,N,N,h.val.size(),dr,dc,da,CUSPARSE_INDEX_32I,CUSPARSE_INDEX_32I,CUSPARSE_INDEX_BASE_ZERO,CUDA_R_64F));
            SPARSE(cusparseCreateDnVec(&vecP,N,p,CUDA_R_64F));
            SPARSE(cusparseCreateDnVec(&vecAP,N,ap,CUDA_R_64F));
            double alpha=1.,beta=0.;
            SPARSE(cusparseSpMV_bufferSize(sp,CUSPARSE_OPERATION_NON_TRANSPOSE,&alpha,matrix,vecP,&beta,vecAP,CUDA_R_64F,CUSPARSE_SPMV_ALG_DEFAULT,&bufferBytes));
            if(bufferBytes)CUDA(cudaMalloc(&workspace,bufferBytes));
        }
        CUDA(cudaDeviceSynchronize());setup_ms=elapsed(start);
    }
    void matvec(){
        const double alpha=1.,beta=0.;
        if(dense)BLAS(cublasDgemv(blas,CUBLAS_OP_N,N,N,&alpha,da,N,p,1,&beta,ap,1));
        else SPARSE(cusparseSpMV(sp,CUSPARSE_OPERATION_NON_TRANSPOSE,&alpha,matrix,vecP,&beta,vecAP,CUDA_R_64F,CUSPARSE_SPMV_ALG_DEFAULT,workspace));
    }
    int cg(){
        CUDA(cudaMemset(dx,0,size_t(N)*8));
        CUDA(cudaMemcpy(r,db,size_t(N)*8,cudaMemcpyDeviceToDevice));
        CUDA(cudaMemcpy(p,db,size_t(N)*8,cudaMemcpyDeviceToDevice));
        double rr;BLAS(cublasDdot(blas,N,r,1,r,1,&rr));const double tolerance=1e-16*rr;
        if(rr==0.)return 0;
        for(int k=1;k<=10*N;++k){
            matvec();double pap;BLAS(cublasDdot(blas,N,p,1,ap,1,&pap));
            if(!(pap>0.))throw std::runtime_error("CG nonpositive denominator");
            double alpha=rr/pap,minus=-alpha;
            BLAS(cublasDaxpy(blas,N,&alpha,p,1,dx,1));
            BLAS(cublasDaxpy(blas,N,&minus,ap,1,r,1));
            double next;BLAS(cublasDdot(blas,N,r,1,r,1,&next));
            if(next<=tolerance){CUDA(cudaDeviceSynchronize());return k;}
            double beta=next/rr,one=1.;BLAS(cublasDscal(blas,N,&beta,p,1));
            BLAS(cublasDaxpy(blas,N,&one,r,1,p,1));rr=next;
        }
        throw std::runtime_error("CG did not converge");
    }
    ~GpuProblem(){
        if(vecP)cusparseDestroyDnVec(vecP);if(vecAP)cusparseDestroyDnVec(vecAP);if(matrix)cusparseDestroySpMat(matrix);
        if(workspace)cudaFree(workspace);if(dr)cudaFree(dr);if(dc)cudaFree(dc);
        for(double* ptr:{da,dx,db,r,p,ap})if(ptr)cudaFree(ptr);
        cublasDestroy(blas);cusparseDestroy(sp);
    }
};

void run(const Problem& problem,bool dense,std::ofstream& file){
    GpuProblem gpu(problem,dense);const int repeats=7,batch=100;
    // Warm and time resident, unchanged-input matrix-vector calls with CUDA events.
    for(int k=0;k<10;++k)gpu.matvec();CUDA(cudaDeviceSynchronize());
    std::vector<double> spmv;
    cudaEvent_t start,stop;CUDA(cudaEventCreate(&start));CUDA(cudaEventCreate(&stop));
    for(int trial=0;trial<repeats;++trial){
        CUDA(cudaEventRecord(start));for(int k=0;k<batch;++k)gpu.matvec();CUDA(cudaEventRecord(stop));CUDA(cudaEventSynchronize(stop));
        float ms;CUDA(cudaEventElapsedTime(&ms,start,stop));spmv.push_back(double(ms)*1000/batch);
    }
    CUDA(cudaEventDestroy(start));CUDA(cudaEventDestroy(stop));
    // Warm once; CPU wall timings include reductions, host synchronization and iterations.
    gpu.cg();std::vector<double> solves;int iterations=0;
    for(int trial=0;trial<repeats;++trial){
        CUDA(cudaDeviceSynchronize());auto begin=Clock::now();iterations=gpu.cg();solves.push_back(elapsed(begin));
    }
    std::vector<double> x(problem.N);CUDA(cudaMemcpy(x.data(),gpu.dx,size_t(problem.N)*8,cudaMemcpyDeviceToHost));
    long double residual=0.,bnorm=0.,error=0.,unorm=0.;
    for(int i=0;i<problem.N;++i){
        double ax=0.;for(int k=problem.row[i];k<problem.row[i+1];++k)ax+=problem.val[k]*x[problem.col[k]];
        residual+=(ax-problem.b[i])*(ax-problem.b[i]);bnorm+=problem.b[i]*problem.b[i];
        error+=(x[i]-problem.exact[i])*(x[i]-problem.exact[i]);unorm+=problem.exact[i]*problem.exact[i];
    }
    double rr=std::sqrt(residual/bnorm),ee=std::sqrt(error/unorm);
    if(!(rr<3e-8))throw std::runtime_error("true residual exceeds verification tolerance");
    const auto densebytes=size_t(problem.N)*problem.N*8;
    const auto csrbytes=problem.val.size()*8+(problem.row.size()+problem.col.size())*sizeof(int);
    file<<std::setprecision(15)<<problem.n<<','<<problem.N<<','<<problem.val.size()<<','
        <<(dense?"cuBLAS_dense_CG":"cuSPARSE_CSR_cuBLAS_CG")<<','<<gpu.setup_ms<<','
        <<quantile(spmv,.5)<<','<<quantile(solves,.5)<<','<<quantile(solves,.25)<<','<<quantile(solves,.75)<<','
        <<iterations<<','<<rr<<','<<ee<<','<<densebytes<<','<<csrbytes<<','
        <<'"'<<joined(solves)<<'"'<<','<<'"'<<joined(spmv)<<'"'<<'\n';file.flush();
    std::cout<<problem.n<<' '<<(dense?"cuBLAS dense":"cuSPARSE CSR")<<" solve_ms="<<quantile(solves,.5)
             <<" resident_matvec_us="<<quantile(spmv,.5)<<" residual="<<rr<<" error="<<ee<<std::endl;
}

int main(){
    try{
        CUDA(cudaSetDevice(0));CUDA(cudaFree(nullptr));cudaDeviceProp prop;CUDA(cudaGetDeviceProperties(&prop,0));
        int runtime,driver,blasversion,sparseversion;CUDA(cudaRuntimeGetVersion(&runtime));CUDA(cudaDriverGetVersion(&driver));
        cublasHandle_t bh;BLAS(cublasCreate(&bh));BLAS(cublasGetVersion(bh,&blasversion));cublasDestroy(bh);
        cusparseHandle_t sh;SPARSE(cusparseCreate(&sh));SPARSE(cusparseGetVersion(sh,&sparseversion));cusparseDestroy(sh);
        std::ofstream env("cfd_cuda_environment.json");
        env<<"{\"gpu\":\""<<prop.name<<"\",\"global_memory_bytes\":"<<prop.totalGlobalMem
           <<",\"cuda_runtime\":"<<runtime<<",\"cuda_driver\":"<<driver<<",\"cublas_version\":"<<blasversion
           <<",\"cusparse_version\":"<<sparseversion<<",\"precision\":\"float64\",\"gpu_count_used\":1,\"solve_trials\":7,\"matvec_calls_per_trial\":100}\n";
        std::cout<<prop.name<<" runtime="<<runtime<<" driver="<<driver<<std::endl;
        std::ofstream file("cfd_cuda_results.csv");
        file<<"n,unknowns,nnz,method,setup_transfer_ms,matvec_gpu_us,solve_ms,solve_q25_ms,solve_q75_ms,iterations,relative_residual,reference_relative_l2_error,dense_matrix_bytes,csr_matrix_bytes,solve_samples_ms,matvec_samples_us\n";
        for(int n:{41}){
            Problem p(n,"cfdpython_pressure_n"+std::to_string(n)+".bin");
            run(p,true,file);run(p,false,file);
        }
    }catch(const std::exception& e){std::cerr<<e.what()<<std::endl;return 1;}
}
