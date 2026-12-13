# CFDPython Step11 reproduction and sparse pressure solve

Upstream: [Barba group CFDPython, Step11](https://github.com/barbagroup/CFDPython/blob/92c8220070824e95402d83f193c4e496f4308dcb/lessons/14_Step_11.ipynb), commit`92c8220070824e95402d83f193c4e496f4308dcb`.
Code copyright(c)2013 Lorena A.Barba and Gilbert F.Forsyth; softwareBSD3-Clause. Instructional material attribution: Copyright(c)Barba group, CC-BY3.0. The complete upstream license remains in `CFDPython_LICENSE`; the reproduction script retains its BSD notice and disclaimer.

## Kept and changed

The reproduction loads original code cells21,23,25,27 verbatim from the pinned notebook: grid/parameters, `build_up_b`, `pressure_poisson`, and `cavity_flow`. Plotting and notebook CSS cells are omitted. Velocity advection/diffusion/pressure-gradient updates, lid and wall boundary assignments, timestep, density and viscosity are unchanged. The sparse-flow variant substitutes only the pressure routine; it assembles one constant mixed-boundary matrix and reuses its LU factors.

The two notebook demonstrations are reproduced independently from zero initial arrays, at100 and700 steps, not by continuing the100-step result. Grid41×41 over[0,2]²; dt0.001,rho1,nu0.1,moving lidu1. These represent times0.1 and0.7; neither is claimed to be a fully converged steady cavity flow.

Pressure conditions are homogeneous Neumann on left/right/bottom and pressure0 on the entire top edge. Eliminating boundary values leaves39²=1,521 interior unknowns and7,449 nonzeros. The reduced operator is negative Laplacian and SPD; RHS is **minus** the upstream interior `b`. The matrix is not periodic and is not point-pinned. Do not remove the RHS mean or apply another gauge.

## Full upstream-flow observations

Each full-flow runtime below is one observation, excluding the already-created LU factorization. The baseline uses50 Jacobi iterations per step and does not enforce a pressure residual tolerance. Therefore these full-flow times must not be presented as a matched-accuracy speed comparison. The relative field changes compare the two discrete trajectories, not errors against a known exact Navier–Stokes solution.

|Steps|Upstream50-Jacobi flow(ms),single|Reused-LU flow(ms),single|Final upstream pressure residual|Relative velocity change|Relative pressure change|
|---|---:|---:|---:|---:|---:|
|100|46.629|10.930|5.82403e-05|4.95425e-05|0.000834117|
|700|326.481|77.888|9.41428e-06|3.13611e-06|3.39698e-05|

## Fixed linear-system comparison

The captured system is the final pressure RHS from the original700-step baseline. Original50-iteration Jacobi is retained with its upstream warm initial pressure as a reproduction diagnostic. For the matched-tolerance comparison, Jacobi and CG start from zero and require true relative residual≤1e-8. LU has no initial guess. The Jacobi iteration count is selected by checking convergence every50 updates, then timed as one call to the original pressure routine with that fixed count.

One warm-up precedes7timed trials. Timing excludes matrix assembly, factorization and residual checks; it includes initial-guess copies/zeros or full-pressure reconstruction. CG callback iteration counting is performed separately from its timing. LU factorization is measured once separately: **1.522208ms**. All trials and quartiles are retained in `cfdpython_results.json`.

|Method|Iterations|Median(ms)|True relative residual|Relative pressure-vector error versus LU|
|---|---:|---:|---:|---:|
|Upstream Jacobi50|50|0.391458|9.41428e-06|0.0029032|
|Jacobi to1e-8 zero start|21400|168.992750|9.94581e-09|7.04945e-06|
|SciPy sparse LU|—|0.045709|4.069e-16|0|
|SciPy CG zero start|199|3.005292|9.62017e-09|5.20467e-08|

The50-iteration result is not a fair speed baseline for converged solvers. Matching a residual tolerance also does not give identical solution error: the residual is sensitive to different error modes. The reported pressure-vector differences retain that distinction.

## Binary for other-library comparisons

`cfdpython_pressure_n41.bin` contains little-endian int32 header `(41,1521,7449)`, int32 CSR row pointers(length1522), int32 columns(length7449), float64 values(length7449), float64 RHS(length1521), and float64 direct-LU discrete reference(length1521). The reference residual is4.069004174973075e-16.

Binary SHA256: `3d1f0af8ad556b665e60e1f17f9555b585a499a4fca0dd10cfa30bedf40faa6a`.

## Verification

Assertions check exact upstream parameters; all wall/pressure boundary assignments; random-vector agreement between the reduced matrix and the full boundary-applied five-point stencil; small-grid SPD; finite flow arrays; convergence of every matched solve; and median arithmetic. The binary was independently parsed and its reference CSR residual recomputed. Ruff F and Python syntax checks pass. Existing installed NumPy/SciPy/threadpoolctl were used with requested single-thread execution; no packages were installed and no remote jobs were launched for this reproduction.

Run from the workspace with:
```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python reproduce_cfdpython.py
```
