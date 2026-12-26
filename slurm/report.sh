#!/bin/bash
# Reference: https://github.com/giovtorres/slurm-docker-cluster
# Efficiency report for one finished job. Usage: bash slurm/report.sh <jobid>
set -euo pipefail
cd /data/f1

{
    seff "$1"
    echo
    sacct -j "$1" --format=JobID,JobName,NodeList,AllocCPUS,ReqMem,MaxRSS,Elapsed,TotalCPU,State
} | tee "results/seff_$1.txt"
