"""Reproduce BarbaCFDPython Step11 and replace only its pressure solve.

Upstream: https://github.com/barbagroup/CFDPython
Pinned commit92c8220070824e95402d83f193c4e496f4308dcb, lessons/14_Step_11.ipynb.
Original software Copyright (c) 2013 Lorena A. Barba, Gilbert F. Forsyth.
Instructional attribution: Copyright (c) Barba group.
See CFDPython_LICENSE for the upstream CC-BY instructional-material terms.

Redistribution and use in source and binary forms, with or without modification,
are permitted provided that the following conditions are met:
1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.
3. Neither the name of the copyright holder nor the names of its contributors
   may be used to endorse or promote products derived from this software without
   specific prior written permission.
THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED.
IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT,
INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE
OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
OF THE POSSIBILITY OF SUCH DAMAGE.

The numerical functions are loaded verbatim from the inspected code cells.
This wrapper changes only the pressure solver for the sparse variant.
"""
from pathlib import Path
import hashlib
import json
import struct
import time

import numpy as np
import scipy
from scipy import sparse
from scipy.sparse.linalg import cg, splu
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parent
TOL=1e-8


def upstream_environment():
    notebook=json.loads((ROOT/'CFDPython_step11.ipynb').read_text())
    env={'numpy':np}
    for index in [21,23,25,27]:
        exec(compile(''.join(notebook['cells'][index]['source']),f'upstream-cell-{index}','exec'),env)
    assert (env['nx'],env['ny'],env['nit'])==(41,41,50)
    assert env['dx']==env['dy']==.05 and env['dt']==.001 and env['rho']==1 and env['nu']==.1
    return env


def pressure_matrix(nx=41,ny=41,dx=.05,dy=.05):
    ix,iy=nx-2,ny-2
    tx=sparse.diags([-np.ones(ix-1),2*np.ones(ix),-np.ones(ix-1)],[-1,0,1],format='lil')
    ty=sparse.diags([-np.ones(iy-1),2*np.ones(iy),-np.ones(iy-1)],[-1,0,1],format='lil')
    tx[0,0]=tx[-1,-1]=1.
    ty[0,0]=1.  # bottom Neumann; top remains Dirichlet0 with diagonal2
    a=(sparse.kron(sparse.eye(iy),tx.tocsr())/dx**2+sparse.kron(ty.tocsr(),sparse.eye(ix))/dy**2).tocsr()
    a.sort_indices()
    return a


def pressure_from_interior(values,shape=(41,41)):
    p=np.zeros(shape)
    p[1:-1,1:-1]=values.reshape(shape[0]-2,shape[1]-2)
    # Preserve the exact upstream boundary-assignment order.
    p[:,-1]=p[:,-2]
    p[0,:]=p[1,:]
    p[:,0]=p[:,1]
    p[-1,:]=0.
    return p


def boundary_check(p):
    assert np.array_equal(p[:,-1],p[:,-2])
    assert np.array_equal(p[0,:],p[1,:])
    assert np.array_equal(p[:,0],p[:,1])
    assert np.count_nonzero(p[-1,:])==0


def relative_residual(a,p,rhs):
    return float(np.linalg.norm(a@p[1:-1,1:-1].ravel()-rhs)/np.linalg.norm(rhs))


def full_flow(nt,method,a,lu):
    env=upstream_environment();captured={}
    original=env['pressure_poisson']
    def pressure(p,dx,dy,b):
        captured['initial']=p.copy();captured['b']=b.copy()
        if method=='upstream_50_Jacobi':return original(p,dx,dy,b)
        return pressure_from_interior(lu.solve(-b[1:-1,1:-1].ravel()),p.shape)
    env['pressure_poisson']=pressure
    shape=(env['ny'],env['nx']);u=np.zeros(shape);v=np.zeros(shape);p=np.zeros(shape)
    start=time.perf_counter()
    u,v,p=env['cavity_flow'](nt,u,v,env['dt'],env['dx'],env['dy'],p,env['rho'],env['nu'])
    duration=(time.perf_counter()-start)*1000
    for value in [u,v,p]:assert np.isfinite(value).all()
    boundary_check(p)
    assert np.all(u[-1,:]==1) and np.all(v[[0,-1],:]==0) and np.all(v[:,[0,-1]]==0)
    captured.update(u=u,v=v,p=p)
    return captured,duration


def timing(fn):
    fn();samples=[]
    for _ in range(7):
        start=time.perf_counter();fn();samples.append((time.perf_counter()-start)*1000)
    return dict(median_ms=float(np.median(samples)),q25_ms=float(np.quantile(samples,.25)),
                q75_ms=float(np.quantile(samples,.75)),samples_ms=samples)


def save_snapshot(a,rhs,reference):
    path=ROOT/'cfdpython_pressure_n41.bin'
    with path.open('wb') as f:
        f.write(struct.pack('<iii',41,a.shape[0],a.nnz))
        f.write(a.indptr.astype('<i4').tobytes());f.write(a.indices.astype('<i4').tobytes())
        f.write(a.data.astype('<f8').tobytes());f.write(rhs.astype('<f8').tobytes());f.write(reference.astype('<f8').tobytes())
    return path.name


def main():
    with threadpool_limits(limits=1):
        a=pressure_matrix();assert a.shape==(1521,1521) and (a-a.T).nnz==0
        setup_start=time.perf_counter();lu=splu(a.tocsc());lu_setup_ms=(time.perf_counter()-setup_start)*1000
        # Check matrix elimination independently against the full boundary-applied stencil.
        rng=np.random.default_rng(2026);p=pressure_from_interior(rng.standard_normal(1521));boundary_check(p)
        negative_lap=(4*p[1:-1,1:-1]-p[1:-1,2:]-p[1:-1,:-2]-p[2:,1:-1]-p[:-2,1:-1])/.05**2
        assert np.allclose(a@p[1:-1,1:-1].ravel(),negative_lap.ravel(),rtol=1e-13,atol=1e-12)
        # Positive spectrum of the separable one-dimensional factors establishes SPD.
        assert np.linalg.eigvalsh(pressure_matrix(5,5,.5,.5).toarray()).min()>0
        flows=[];saved=None
        for nt in [100,700]:
            upstream,baseline_ms=full_flow(nt,'upstream_50_Jacobi',a,lu)
            changed,changed_ms=full_flow(nt,'sparse_LU',a,lu)
            rhs=-upstream['b'][1:-1,1:-1].ravel()
            flows.append(dict(nt=nt,simulated_time=nt*.001,
                upstream_50_single_run_ms=baseline_ms,sparse_lu_single_run_ms=changed_ms,
                upstream_final_pressure_relative_residual=relative_residual(a,upstream['p'],rhs),
                velocity_change_relative_l2=float(np.sqrt(np.sum((changed['u']-upstream['u'])**2+(changed['v']-upstream['v'])**2)/np.sum(upstream['u']**2+upstream['v']**2))),
                pressure_change_relative_l2=float(np.linalg.norm(changed['p']-upstream['p'])/np.linalg.norm(upstream['p']))))
            print('full flow',nt,flows[-1],flush=True)
            if nt==700:saved=upstream
        rhs=-saved['b'][1:-1,1:-1].ravel();initial=saved['initial'].copy();reference=lu.solve(rhs)
        snapshot=save_snapshot(a,rhs,reference)
        env=upstream_environment();original=env['pressure_poisson']
        def jacobi_n(count,warm_start=False):
            env['nit']=count
            start=initial.copy() if warm_start else np.zeros_like(initial)
            return original(start,.05,.05,saved['b'])
        # Find a converged count using50-iteration checks on this fixed RHS.
        env['nit']=50;p=np.zeros_like(initial);count=0
        while relative_residual(a,p,rhs)>TOL and count<100000:
            p=original(p,.05,.05,saved['b']);count+=50
        assert count<100000 and relative_residual(a,p,rhs)<=TOL
        def direct():return pressure_from_interior(lu.solve(rhs))
        def iterative_zero():
            x,info=cg(a,rhs,x0=np.zeros_like(rhs),rtol=TOL,atol=0.,maxiter=20000)
            assert info==0
            return pressure_from_interior(x)
        zero_iterations=[0]
        def zero_callback(_):zero_iterations[0]+=1
        _,info=cg(a,rhs,x0=np.zeros_like(rhs),rtol=TOL,atol=0.,maxiter=20000,callback=zero_callback);assert info==0
        rows=[]
        for label,fn,nit in [('Upstream Jacobi50',lambda:jacobi_n(50,True),50),('Jacobi to1e-8 zero start',lambda:jacobi_n(count),count),('SciPy sparse LU',direct,None),('SciPy CG zero start',iterative_zero,zero_iterations[0])]:
            t=timing(fn);value=fn();boundary_check(value);res=relative_residual(a,value,rhs)
            if label!='Upstream Jacobi50':assert res<=TOL
            rows.append(dict(method=label,iterations=nit,relative_residual=res,
                relative_error_vs_LU=float(np.linalg.norm(value[1:-1,1:-1].ravel()-reference)/np.linalg.norm(reference)),**t))
            print('snapshot',rows[-1],flush=True)
        result=dict(upstream=dict(repository='https://github.com/barbagroup/CFDPython',commit='92c8220070824e95402d83f193c4e496f4308dcb',
                    notebook='lessons/14_Step_11.ipynb',notebook_sha256=hashlib.sha256((ROOT/'CFDPython_step11.ipynb').read_bytes()).hexdigest(),
                    code_cells_loaded_verbatim=[21,23,25,27],license='BSD3-Clause software; CC-BY3 instructional material; local CFDPython_LICENSE'),
                    model=dict(nx=41,ny=41,domain=[0,2,0,2],rho=1.,nu=.1,dt=.001,lid_velocity=1.,
                    velocity_boundary='no slip other walls; top u1; exact upstream corner order',pressure_boundary='left/right/bottom homogeneous Neumann; top homogeneous Dirichlet'),
                    precision='float64',numpy=np.__version__,scipy=scipy.__version__,requested_blas_threads=1,
                    full_flow_cases=flows,snapshot=dict(source='last pressure RHS of independently reset nt700 upstream run',
                    unknowns=a.shape[0],nnz=a.nnz,rhs_norm=float(np.linalg.norm(rhs)),binary=snapshot,
                    initial_guess='UpstreamJacobi50 uses pressure from before its final update; matched-toleranceJacobi andCG use zeros; LU needs no initial guess',
                    matched_relative_tolerance=TOL,jacobi_convergence_checked_every=50,lu_setup_single_ms=lu_setup_ms,
                    timing='one warmup+7trials; excludes matrix assembly/factorization and residual checks; includes pressure-array reconstruction or initial guess copy',runs=rows),
                    interpretation='Original50Jacobiiterations do not enforce a residual tolerance. Full-flow differences arise from pressure accuracy; fixed50 runtime is not a fair matched-accuracy speed baseline.')
        (ROOT/'cfdpython_results.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':main()
