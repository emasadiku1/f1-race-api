#!/bin/bash
# Reference: https://github.com/giovtorres/slurm-docker-cluster
#SBATCH --job-name=lap_optimized
#SBATCH --partition=cpu
#SBATCH --chdir=/data/f1
#SBATCH --output=logs/%x_%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=768M
#SBATCH --time=00:10:00
#SBATCH --acctg-freq=task=1   # sample memory every second (default is 30 s)

# Optimized: uses all reserved CPUs, loads only what it needs, asks for less memory.
set -euo pipefail

echo "Job $SLURM_JOB_ID on $(hostname) with $SLURM_CPUS_PER_TASK CPUs"
srun --cpus-per-task="$SLURM_CPUS_PER_TASK" venv/bin/python -m src.ml.lap_time_train --n-jobs "$SLURM_CPUS_PER_TASK" --compact
