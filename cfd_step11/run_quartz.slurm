#!/bin/bash
#SBATCH --job-name=cfd-step11-libs
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=h100-debug
#SBATCH --gpus=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:05:00
#SBATCH --output=cfd-%j.out
#SBATCH --error=cfd-%j.err
set -euo pipefail
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
hostname > quartz_host.txt
lscpu > quartz_cpu.txt
(
  module purge
  module load intel/22.3
  export PETSC_DIR=/N/soft/rhel8/petsc/intel/3.21.2
  export PATH=/N/soft/rhel8/mvapich/intel/2.3.5/bin:$PATH
  export LD_LIBRARY_PATH=$PETSC_DIR/lib:/N/soft/rhel8/mvapich/intel/2.3.5/lib:${LD_LIBRARY_PATH:-}
  export MV2_ENABLE_AFFINITY=0
  export MV2_USE_CUDA=0
  unset PETSC_OPTIONS PETSC_OPTIONS_YAML
  mpicc -O3 -std=c99 pressure_petsc.c -I$PETSC_DIR/include -L$PETSC_DIR/lib -Wl,-rpath,$PETSC_DIR/lib -lpetsc -lm -o pressure_petsc
  mpiexec -n 1 ./pressure_petsc
)
module load cudatoolkit/12.8
nvcc --version > nvcc_version.txt
nvidia-smi > nvidia_smi.txt
nvcc -O3 -std=c++17 pressure_cuda.cu -lcublas -lcusparse -o pressure_cuda
./pressure_cuda
