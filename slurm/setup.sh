#!/bin/bash
# Reference: https://github.com/giovtorres/slurm-docker-cluster
# One-time setup inside slurmctld. /data is shared with the compute nodes,
# so a virtual environment created here is visible to every job.
set -euo pipefail
cd /data/f1

mkdir -p logs results
python3 -m venv venv
venv/bin/pip install --quiet -r requirements-api.txt  # same pinned versions as the API image
venv/bin/python -c "import numpy, pandas, sklearn; print('numpy', numpy.__version__, '| pandas', pandas.__version__, '| scikit-learn', sklearn.__version__)"
ls -lh data/raw
