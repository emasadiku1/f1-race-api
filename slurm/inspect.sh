#!/bin/bash
# What does the course's Slurm container actually offer? Run inside slurmctld.

section() { printf '\n=== %s ===\n' "$1"; }

section "Slurm version";  sinfo --version
section "Nodes";          sinfo -N -o "%N %P %t %c %m"
section "Partition";      scontrol show partition cpu
section "Scheduling and accounting settings"
scontrol show config | grep -E "^(SelectType|SelectTypeParameters|TaskPlugin|JobAcctGather|AccountingStorageType)"
section "Resource limits (cgroup.conf)"; grep -v '^#' /etc/slurm/cgroup.conf
section "Python";         python3 --version
python3 -c "import sklearn" 2>/dev/null && echo "scikit-learn: installed" || echo "scikit-learn: not installed"
section "Tools";          command -v seff sacct
