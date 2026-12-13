#!/bin/bash
#SBATCH --job-name=pde-cuda-libs
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --partition=h100-debug
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=quartz-%j.out
#SBATCH --error=quartz-%j.err
set -euo pipefail
module load cudatoolkit/12.8
export OMP_NUM_THREADS=1
hostname > run_host.txt
nvcc --version > nvcc_version.txt
nvidia-smi > nvidia_smi.txt
nvcc -O3 -std=c++17 benchmark_cuda.cu -lcublas -lcusparse -o benchmark_cuda
./benchmark_cuda
