/* PETSc CPU KSP comparison for CFDPython Step11 pressure snapshot. */
#include <petscksp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

typedef struct {
  int32_t n, N, nnz;
  int32_t *row32, *col32;
  PetscInt *row, *col;
  double *val, *rhs, *reference;
} Snapshot;

static PetscErrorCode ReadSnapshot(const char *path, Snapshot *s)
{
  FILE *f;
  PetscFunctionBeginUser;
  f = fopen(path, "rb");
  PetscCheck(f, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "Cannot open %s", path);
  PetscCheck(fread(&s->n, 4, 1, f)==1 && fread(&s->N, 4, 1, f)==1 && fread(&s->nnz, 4, 1, f)==1,
             PETSC_COMM_SELF, PETSC_ERR_FILE_READ, "Invalid header in %s", path);
  PetscCheck(s->N>0 && s->nnz>0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "Bad dimensions");
  PetscCall(PetscMalloc1(s->N+1, &s->row32));
  PetscCall(PetscMalloc1(s->nnz, &s->col32));
  PetscCall(PetscMalloc1(s->N+1, &s->row));
  PetscCall(PetscMalloc1(s->nnz, &s->col));
  PetscCall(PetscMalloc1(s->nnz, &s->val));
  PetscCall(PetscMalloc1(s->N, &s->rhs));
  PetscCall(PetscMalloc1(s->N, &s->reference));
  PetscCheck(fread(s->row32,4,s->N+1,f)==(size_t)s->N+1 && fread(s->col32,4,s->nnz,f)==(size_t)s->nnz,
             PETSC_COMM_SELF,PETSC_ERR_FILE_READ,"Invalid indices");
  PetscCheck(fread(s->val,8,s->nnz,f)==(size_t)s->nnz && fread(s->rhs,8,s->N,f)==(size_t)s->N && fread(s->reference,8,s->N,f)==(size_t)s->N,
             PETSC_COMM_SELF,PETSC_ERR_FILE_READ,"Invalid values");
  fclose(f);
  for (PetscInt i=0;i<=s->N;++i) s->row[i]=(PetscInt)s->row32[i];
  for (PetscInt i=0;i<s->nnz;++i) s->col[i]=(PetscInt)s->col32[i];
  PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode FreeSnapshot(Snapshot *s)
{
  PetscFunctionBeginUser;
  PetscCall(PetscFree(s->row32)); PetscCall(PetscFree(s->col32));
  PetscCall(PetscFree(s->row)); PetscCall(PetscFree(s->col));
  PetscCall(PetscFree(s->val)); PetscCall(PetscFree(s->rhs)); PetscCall(PetscFree(s->reference));
  PetscFunctionReturn(PETSC_SUCCESS);
}

static int CompareDouble(const void *a,const void *b)
{ double x=*(const double*)a,y=*(const double*)b;return (x>y)-(x<y); }
static double Quantile(const double input[7],double q)
{
  double sorted[7];for(int i=0;i<7;++i)sorted[i]=input[i];
  qsort(sorted,7,sizeof(double),CompareDouble);
  double position=6*q;int lo=(int)position,hi=lo<6?lo+1:lo;
  return sorted[lo]+(position-lo)*(sorted[hi]-sorted[lo]);
}

static PetscErrorCode Benchmark(const Snapshot *s, const char *label, FILE *out)
{
  Mat A;Vec b,x;KSP ksp;PC pc;PetscLogDouble start,stop;
  double setup_ms,times[7];PetscInt iterations;KSPConvergedReason reason;
  PetscFunctionBeginUser;
  PetscCall(MatCreateSeqAIJWithArrays(PETSC_COMM_SELF,s->N,s->N,s->row,s->col,(PetscScalar*)s->val,&A));
  PetscCall(MatSetOption(A,MAT_SYMMETRIC,PETSC_TRUE));
  PetscCall(MatSetOption(A,MAT_SPD,PETSC_TRUE));
  PetscCall(VecCreateSeq(PETSC_COMM_SELF,s->N,&b)); PetscCall(VecDuplicate(b,&x));
  {
    PetscScalar *v;PetscCall(VecGetArray(b,&v));
    for(PetscInt i=0;i<s->N;++i)v[i]=(PetscScalar)s->rhs[i];
    PetscCall(VecRestoreArray(b,&v));
  }
  PetscCall(KSPCreate(PETSC_COMM_SELF,&ksp)); PetscCall(KSPSetOperators(ksp,A,A));
  PetscCall(KSPSetType(ksp,KSPCG)); PetscCall(KSPGetPC(ksp,&pc));
  if (!strcmp(label,"none")) PetscCall(PCSetType(pc,PCNONE));
  else if (!strcmp(label,"gamg")) PetscCall(PCSetType(pc,PCGAMG));
  else {
    PetscCall(PCSetType(pc,PCHYPRE)); PetscCall(PCHYPRESetType(pc,"boomeramg"));
    PetscCall(PetscOptionsSetValue(NULL,"-pc_hypre_boomeramg_max_iter","1"));
    PetscCall(PetscOptionsSetValue(NULL,"-pc_hypre_boomeramg_tol","0"));
    PetscCall(PetscOptionsSetValue(NULL,"-pc_hypre_boomeramg_relax_type_all","symmetric-SOR/Jacobi"));
  }
  PetscCall(KSPSetNormType(ksp,KSP_NORM_UNPRECONDITIONED));
  PetscCall(KSPSetTolerances(ksp,1e-8,1e-50,PETSC_DEFAULT,100000));
  PetscCall(KSPSetInitialGuessNonzero(ksp,PETSC_FALSE));
  PetscCall(KSPSetFromOptions(ksp));
  PetscCall(PetscTime(&start)); PetscCall(KSPSetUp(ksp)); PetscCall(PetscTime(&stop)); setup_ms=1000*(stop-start);
  PetscCall(VecSet(x,0)); PetscCall(KSPSolve(ksp,b,x));
  for(int trial=0;trial<7;++trial) {
    PetscCall(PetscTime(&start)); PetscCall(VecSet(x,0)); PetscCall(KSPSolve(ksp,b,x)); PetscCall(PetscTime(&stop));
    times[trial]=1000*(stop-start);
    PetscCall(KSPGetConvergedReason(ksp,&reason));
    PetscCheck(reason>0,PETSC_COMM_SELF,PETSC_ERR_NOT_CONVERGED,"KSP failed for %s",label);
  }
  PetscCall(KSPGetIterationNumber(ksp,&iterations));
  {
    const PetscScalar *v;long double residual=0,bnorm=0,error=0,refnorm=0;
    PetscCall(VecGetArrayRead(x,&v));
    for(PetscInt i=0;i<s->N;++i){
      long double av=0;
      for(PetscInt k=s->row[i];k<s->row[i+1];++k)av+=(long double)s->val[k]*PetscRealPart(v[s->col[k]]);
      long double r=av-s->rhs[i],e=PetscRealPart(v[i])-s->reference[i];
      residual+=r*r;bnorm+=(long double)s->rhs[i]*s->rhs[i];
      error+=e*e;refnorm+=(long double)s->reference[i]*s->reference[i];
    }
    double rr=sqrtl(residual/bnorm),ee=sqrtl(error/refnorm);
    PetscCall(VecRestoreArrayRead(x,&v));
    PetscCheck(rr<3e-8,PETSC_COMM_SELF,PETSC_ERR_NOT_CONVERGED,"True residual %.15g exceeds check",rr);
    fprintf(out,"%d,%d,%d,%s,%.15g,%.15g,%.15g,%.15g,%" PetscInt_FMT ",%.15g,%.15g,\"",s->n,s->N,s->nnz,label,setup_ms,Quantile(times,.5),Quantile(times,.25),Quantile(times,.75),iterations,rr,ee);
    for(int i=0;i<7;++i)fprintf(out,"%s%.15g",i?";":"",times[i]);
    fprintf(out,"\"\n");fflush(out);
    PetscCall(PetscPrintf(PETSC_COMM_SELF,"n%d %s setup %.3fms solve %.3fms iterations %" PetscInt_FMT " residual %.3e\n",s->n,label,setup_ms,Quantile(times,.5),iterations,rr));
  }
  PetscCall(KSPDestroy(&ksp)); PetscCall(VecDestroy(&b)); PetscCall(VecDestroy(&x)); PetscCall(MatDestroy(&A));
  PetscFunctionReturn(PETSC_SUCCESS);
}

int main(int argc,char **argv)
{
  PetscMPIInt size;char version[512];FILE *out,*env;
  PetscCall(PetscInitialize(&argc,&argv,NULL,NULL));
  PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD,&size));
  PetscCheck(size==1,PETSC_COMM_WORLD,PETSC_ERR_SUP,"Benchmark needs exactly one MPI rank");
#if defined(PETSC_USE_COMPLEX) || defined(PETSC_USE_REAL_SINGLE)
  SETERRQ(PETSC_COMM_WORLD,PETSC_ERR_SUP,"Benchmark requires real double PETSc");
#endif
  PetscCall(PetscGetVersion(version,sizeof(version)));
  env=fopen("cfd_petsc_environment.txt","w");fprintf(env,"%s\nMPI ranks: 1\nRequested OMP/MKL/OpenBLAS threads: 1\n",version);
#if defined(PETSC_USE_DEBUG)
  fprintf(env,"PETSc debug build: yes\n");
#else
  fprintf(env,"PETSc debug build: no\n");
#endif
  fclose(env);
  out=fopen("cfd_petsc_results.csv","w");
  PetscCheck(out,PETSC_COMM_SELF,PETSC_ERR_FILE_OPEN,"Cannot open result file");
  fprintf(out,"n,unknowns,nnz,preconditioner,setup_ms,solve_ms,q25_ms,q75_ms,iterations,relative_residual,relative_error_vs_discrete_reference,samples_ms\n");
  for(int n=41;n<=41;++n){
    Snapshot s={0};char path[128];snprintf(path,sizeof(path),"cfdpython_pressure_n%d.bin",n);PetscCall(ReadSnapshot(path,&s));
    PetscCall(Benchmark(&s,"none",out)); PetscCall(Benchmark(&s,"gamg",out)); PetscCall(Benchmark(&s,"hypre_boomeramg",out));
    PetscCall(FreeSnapshot(&s));
  }
  fclose(out);PetscCall(PetscFinalize());return 0;
}
