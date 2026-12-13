# Sparse PDE benchmarks

Reproducible Poisson, heat-equation, and CFD Python Step 11 experiments using NumPy/SciPy, PETSc/hypre, cuBLAS, and cuSPARSE. All numerical inputs here are synthetic or generated from the public teaching example. No participant recordings or clinical data are included.

## Experiments

- `poisson_heat/`: finite-difference Poisson systems, CPU/CUDA solver timings, heat time/space convergence, and implicit-factor reuse. See `results.json` and `cuda_results.csv` for all samples and numerical checks.
- `cfd_step11/`: reproduction of Barba and Forsyth's lid-driven cavity, sparse pressure replacement, and a fixed-system solver comparison. The exact upstream notebook and license are retained. `cfdpython_notes.md` explains unchanged discretization, mixed pressure boundaries, and timing scope.

### CPU reproduction

With NumPy, SciPy, PyTorch, threadpoolctl and matplotlib already installed:

```sh
cd poisson_heat
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python benchmark_pdes.py
cd ../cfd_step11
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 python reproduce_cfdpython.py
python make_figure.py
```

### CUDA and PETSc

CUDA sources call NVIDIA libraries directly. The included Slurm examples record the tested compiler/library module paths; set your own account and adapt site-specific paths before using them. The saved pressure snapshot permits identical inputs across backends. PETSc results use an installed debug-enabled 3.21.2 CPU build, not an optimized release build.

Seven solve samples follow warm-up. Setup and solve costs are kept distinct. The pressure comparison targets true relative residual 1e-8 from zero; the notebook's original 50 warm-started Jacobi iterations are only a reproduction diagnostic. Matching residual tolerance does not imply identical solution error. CPU and GPU runs use different hardware; no universal library ranking is claimed.

## Attribution

Lorena A. Barba and Gilbert F. Forsyth (2018), *CFD Python: the 12 steps to Navier–Stokes equations*, Journal of Open Source Education 1(9),21. https://doi.org/10.21105/jose.00021

Original notebook: https://github.com/barbagroup/CFDPython/blob/92c8220070824e95402d83f193c4e496f4308dcb/lessons/14_Step_11.ipynb

The notebook software's BSD-3-Clause copyright, conditions and disclaimer are preserved in `cfd_step11/CFDPython_LICENSE` and the derived Python source. Instructional material retains its upstream Creative Commons attribution terms. These benchmarks and backend additions were prepared by Pradyot Bathuri for a sparse-computing course project. The original teaching solver is credited to its authors.

Data and code versions in this repository preserve the measured December 12, 2026 experiments. Runtime values vary by hardware and environment.
