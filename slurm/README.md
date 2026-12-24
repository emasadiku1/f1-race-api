# Slurm workload

Trains the lap-time regression model (`src/ml/lap_time_train.py`) as a Slurm job on
[giovtorres/slurm-docker-cluster](https://github.com/giovtorres/slurm-docker-cluster)
(tested against commit 9001503 configuration, Slurm 26.05).

| File | Purpose |
|---|---|
| `inspect.sh` | Shows what the cluster offers |
| `setup.sh` | Creates the Python environment in `/data/f1` |
| `train_baseline.sh` | Job: 4 CPUs and 4 GB reserved, one core used |
| `train_optimized.sh` | Job: all 4 CPUs used, compact loading, 768 MB |
| `report.sh` | `seff` and `sacct` for one job |
| `results/` | Job logs and efficiency reports |

## Run

Copy `src/`, `slurm/`, `requirements-api.txt` and the files `lap_times.csv`, `races.csv`
and `results.csv` to `/data/f1` in the `slurmctld` container, then:

    bash slurm/setup.sh
    sbatch slurm/train_baseline.sh
    sbatch slurm/train_optimized.sh    # after the first job has finished
    bash slurm/report.sh <jobid>
