"""Reproducible CPU benchmarks with manufactured PDE solutions; no research data."""
from pathlib import Path
import csv
import gc
import json
import platform
import sys
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np
import scipy
from scipy import fft, linalg, sparse
from scipy.sparse import linalg as sla
import torch
from threadpoolctl import threadpool_info, threadpool_limits

OUT = Path(__file__).resolve().parent
REPEATS = 7
RTOL = 1e-10


def measure(fn, repeats=REPEATS):
    """One warm-up, then independent timed calls; validation is outside timing."""
    fn()
    samples = []
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        for _ in range(repeats):
            start = time.perf_counter_ns()
            fn()
            samples.append((time.perf_counter_ns() - start) * 1e-6)
    finally:
        if was_enabled:
            gc.enable()
    return dict(median_ms=float(np.median(samples)),
                q25_ms=float(np.quantile(samples, .25)),
                q75_ms=float(np.quantile(samples, .75)), samples_ms=samples)


def poisson(n):
    h = 1 / (n + 1)
    x = np.arange(1, n + 1) * h
    xx, yy = np.meshgrid(x, x, indexing="ij")
    ax, ay = xx * (1 - xx), yy * (1 - yy)
    exact = ax * ay * np.exp(xx + yy)
    rhs = np.exp(xx + yy) * ((3 * xx + xx**2) * ay + (3 * yy + yy**2) * ax)
    t = sparse.diags([-np.ones(n-1), 2*np.ones(n), -np.ones(n-1)], [-1, 0, 1], format="csr")
    a = (sparse.kronsum(t, t, format="csr") / h**2).tocsr()
    a.sort_indices()
    return a, rhs.ravel(), exact.ravel(), h


def torch_matrix(a):
    return torch.sparse_csr_tensor(
        torch.tensor(a.indptr, dtype=torch.int64),
        torch.tensor(a.indices, dtype=torch.int64),
        torch.tensor(a.data, dtype=torch.float64), size=a.shape)


def torch_cg(a, b):
    """Standard unpreconditioned CG implemented here with PyTorch CSR matvecs."""
    x = torch.zeros_like(b)
    r = b.clone()
    p = r.clone()
    rr = torch.dot(r, r)
    threshold = RTOL**2 * float(rr)
    if float(rr) == 0:
        return x, 0
    for k in range(1, 10 * b.numel() + 1):
        ap = torch.mv(a, p)
        alpha = rr / torch.dot(p, ap)
        x = x + alpha * p
        r = r - alpha * ap
        next_rr = torch.dot(r, r)
        if float(next_rr) <= threshold:
            return x, k
        p = r + (next_rr / rr) * p
        rr = next_rr
    raise RuntimeError("PyTorch CG did not converge")


def dst_eigenvalues(n, h):
    one = 4 / h**2 * np.sin(np.pi * np.arange(1, n + 1) / (2 * (n + 1)))**2
    return one[:, None] + one[None, :]


def dst_solve(b, eigenvalues):
    shape = eigenvalues.shape
    return fft.idstn(fft.dstn(b.reshape(shape), type=1, norm="ortho") / eigenvalues,
                     type=1, norm="ortho").ravel()


def sparse_bytes(a):
    return int(a.data.nbytes + a.indices.nbytes + a.indptr.nbytes)


def benchmark_poisson():
    rows = []
    for n in [16, 32, 64, 128]:
        a, b, exact, h = poisson(n)
        assembly = measure(lambda: poisson(n))
        implementations = []
        if n <= 32:
            dense = a.toarray()
            implementations.append(("NumPy dense LU", measure(a.toarray),
                                    lambda: np.linalg.solve(dense, b), None,
                                    int(dense.nbytes)))
        setup = measure(lambda: sla.splu(a.tocsc()))
        lu = sla.splu(a.tocsc())
        implementations.append(("SciPy SuperLU", setup, lambda: lu.solve(b), None,
                                int(sparse_bytes(lu.L) + sparse_bytes(lu.U) + lu.perm_r.nbytes + lu.perm_c.nbytes)))
        iterations = [0]
        def callback(_):
            iterations[0] += 1
        sol, info = sla.cg(a, b, x0=np.zeros_like(b), rtol=RTOL, atol=0.,
                           maxiter=10*b.size, callback=callback)
        assert info == 0
        def scipy_cg():
            x, flag = sla.cg(a, b, rtol=RTOL, atol=0., maxiter=10*b.size)
            if flag != 0:
                raise RuntimeError(flag)
            return x
        implementations.append(("SciPy CG", None, scipy_cg, iterations[0], 0))
        prep = measure(lambda: (torch_matrix(a), torch.tensor(b, dtype=torch.float64)))
        ta, tb = torch_matrix(a), torch.tensor(b, dtype=torch.float64)
        _, nit = torch_cg(ta, tb)
        implementations.append(("PyTorch CSR CG (custom)", prep,
                                lambda: torch_cg(ta, tb)[0].numpy(), nit,
                                int(ta.values().numel()*8 + ta.col_indices().numel()*8 + ta.crow_indices().numel()*8)))
        eig = dst_eigenvalues(n, h)
        implementations.append(("SciPy DST-I", measure(lambda: dst_eigenvalues(n, h)),
                                lambda: dst_solve(b, eig), None, int(eig.nbytes)))
        for method, setup, solve, nit, storage in implementations:
            timing = measure(solve)
            x = solve()
            residual = float(np.linalg.norm(a @ x - b) / np.linalg.norm(b))
            error = float(np.linalg.norm(x-exact) / np.linalg.norm(exact))
            assert residual < 3e-10, (method, n, residual)
            assert np.all(np.isfinite(x))
            row = dict(n=n, unknowns=n*n, h=h, nnz=a.nnz, method=method,
                       assembly=assembly, setup=setup, solve=timing,
                       setup_plus_solve_ms=timing['median_ms'] + (setup['median_ms'] if setup else 0.),
                       iterations=nit, relative_residual=residual, relative_l2_error=error,
                       csr_storage_bytes=sparse_bytes(a), dense_matrix_bytes=int(a.shape[0]**2*8),
                       method_aux_storage_bytes=storage)
            rows.append(row)
            print("Poisson", n, method, "total ms", round(row['setup_plus_solve_ms'], 4),
                  "res", f"{residual:.2e}", "error", f"{error:.2e}", flush=True)
    return rows


def heat_setup(n):
    h = 1 / (n + 1)
    x = h*np.arange(1, n+1)
    a = sparse.diags([-np.ones(n-1), 2*np.ones(n), -np.ones(n-1)], [-1, 0, 1], format="csc") / h**2
    y0 = np.sin(np.pi*x) + .2*np.sin(3*np.pi*x)
    return h, x, a, y0


def heat_exact(x, t, h=None):
    rates = [(j*np.pi)**2 if h is None else 4/h**2 * np.sin(j*np.pi*h/2)**2 for j in [1, 3]]
    return np.exp(-rates[0]*t)*np.sin(np.pi*x) + .2*np.exp(-rates[1]*t)*np.sin(3*np.pi*x)


def heat_run(n, steps, method, backend="banded_reuse", final=.05):
    h, x, a, y = heat_setup(n)
    dt = final/steps
    theta = {"FE": 0., "BE": 1., "CN": .5}[method]
    if theta == 0:
        for _ in range(steps):
            y = y - dt*(a @ y)
        return y
    left = sparse.eye(n, format="csc") + theta*dt*a
    right = sparse.eye(n, format="csc") - (1-theta)*dt*a
    if backend == "banded_reuse":
        band = np.zeros((2, n))
        band[0] = 1 + 2*theta*dt/h**2
        band[1, :-1] = -theta*dt/h**2
        factor = linalg.cholesky_banded(band, lower=True, check_finite=False)
        solve = lambda b: linalg.cho_solve_banded((factor, True), b, check_finite=False)
    elif backend == "sparse_reuse":
        factor = sla.splu(left)
        solve = factor.solve
    elif backend == "sparse_refactor":
        solve = lambda b: sla.splu(left).solve(b)
    else:
        raise ValueError(backend)
    for _ in range(steps):
        y = solve(right @ y)
    return y


def heat_mode_check(n, steps, method, final=.05):
    h, x, a, initial = heat_setup(n)
    dt = final/steps
    theta = {"FE": 0., "BE": 1., "CN": .5}[method]
    expected = np.zeros(n)
    for j, weight in [(1, 1.), (3, .2)]:
        rate = 4/h**2*np.sin(j*np.pi*h/2)**2
        amp = (1-(1-theta)*dt*rate)/(1+theta*dt*rate)
        expected += weight*amp**steps*np.sin(j*np.pi*x)
    got = heat_run(n, steps, method)
    assert np.linalg.norm(got-expected)/np.linalg.norm(expected) < 2e-11


def benchmark_heat():
    temporal = []
    n = 31
    h, x, _, _ = heat_setup(n)
    semidiscrete = heat_exact(x, .05, h)
    for method in ["FE", "BE", "CN"]:
        for steps in [128, 256, 512, 1024]:
            heat_mode_check(n, steps, method)
            value = heat_run(n, steps, method)
            error = float(np.linalg.norm(value-semidiscrete)/np.linalg.norm(semidiscrete))
            dt = .05/steps
            row = dict(method=method,n=n,steps=steps,dt=dt,dt_over_h2=dt/h**2,
                       relative_temporal_error=error,timing=measure(lambda: heat_run(n, steps, method)))
            if method=="FE":assert dt/h**2<=.5
            temporal.append(row)
    spatial = []
    for n in [15, 31, 63, 127]:
        h, x, _, _ = heat_setup(n)
        continuum=heat_exact(x,.05)
        # Exact solution of the spatially discretized ODE isolates spatial error.
        value=heat_exact(x,.05,h)
        spatial.append(dict(n=n,h=h,relative_spatial_error=float(np.linalg.norm(value-continuum)/np.linalg.norm(continuum))))
    backends=[]
    for n in [255, 1023, 4095]:
        solutions=[]
        for backend in ["sparse_refactor","sparse_reuse","banded_reuse"]:
            timing=measure(lambda: heat_run(n,200,"BE",backend))
            y=heat_run(n,200,"BE",backend)
            solutions.append(y)
            backends.append(dict(n=n,steps=200,dt=.05/200,method="BE",backend=backend,timing=timing))
            print("Heat",n,backend,round(timing['median_ms'],3),"ms",flush=True)
        for y in solutions[1:]:
            assert np.linalg.norm(y-solutions[0])/np.linalg.norm(solutions[0])<1e-9
    return dict(temporal=temporal,spatial=spatial,backend_timings=backends)


def self_checks():
    a,b,exact,h=poisson(3)
    assert a.shape==(9,9) and a.nnz==33
    assert (a-a.T).nnz==0
    assert np.min(np.linalg.eigvalsh(a.toarray()))>0
    # Interior manufactured forcing agrees with analytic derivatives independently.
    xx,yy=.37,.62
    u=lambda x,y:x*(1-x)*y*(1-y)*np.exp(x+y)
    eps=1e-4
    finite=-(u(xx+eps,yy)-2*u(xx,yy)+u(xx-eps,yy)+u(xx,yy+eps)-2*u(xx,yy)+u(xx,yy-eps))/eps**2
    expected=np.exp(xx+yy)*((3*xx+xx**2)*yy*(1-yy)+(3*yy+yy**2)*xx*(1-xx))
    assert abs(finite-expected)/abs(expected)<1e-6
    zero=torch.zeros(2,dtype=torch.float64)
    z,k=torch_cg(torch_matrix(sparse.eye(2,format="csr")),zero)
    assert k==0 and torch.equal(z,zero)
    for method in ["FE","BE","CN"]:heat_mode_check(7,128,method)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_default_dtype(torch.float64)
    torch.set_grad_enabled(False)
    with threadpool_limits(limits=1):
        self_checks()
        environment=dict(timestamp=datetime.now(ZoneInfo("America/Indiana/Indianapolis")).isoformat(),
                         python=sys.version,platform=platform.platform(),machine=platform.machine(),
                         numpy=np.__version__,scipy=scipy.__version__,torch=torch.__version__,
                         torch_threads=torch.get_num_threads(),threadpools=threadpool_info(),
                         precision="float64",device="CPU",repeats=REPEATS,warmups=1,cg_rtol=RTOL)
        results=dict(environment=environment,poisson=benchmark_poisson(),heat=benchmark_heat())
        (OUT/"results.json").write_text(json.dumps(results,indent=2)+"\n")
        with (OUT/"poisson_summary.csv").open("w",newline="") as f:
            fields=["n","unknowns","method","setup_plus_solve_ms","relative_residual","relative_l2_error","iterations","csr_storage_bytes","dense_matrix_bytes"]
            writer=csv.DictWriter(f,fieldnames=fields,extrasaction="ignore");writer.writeheader();writer.writerows(results["poisson"])
        print("Saved",OUT/"results.json",flush=True)


if __name__=="__main__":
    main()
