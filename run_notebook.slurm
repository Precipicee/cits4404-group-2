#!/bin/bash
#SBATCH --job-name=cits4404_bots
# UWA HPC: general CPU queue is `work` (default); `sinfo` lists partitions — there is no `cpu`.
#SBATCH --partition=work
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=03:00:00
#SBATCH --output=logs/bots_%j.out
#SBATCH --error=logs/bots_%j.err

# CITS4404 Group 2 — full notebook run.
# Pure numpy/pandas/matplotlib + scipy.stats. CPU only — no GPU needed.
# Full run ~60–90+ min; heavy cells (e.g. meta-parameter sweep) need >15 min each or nbconvert raises CellTimeoutError.

set -euo pipefail

# Cluster Anaconda module (Python 3.12 here) — same stack your other Slurm jobs use.
# Avoid ad-hoc scratch envs like lm_poly on batch unless they were built for this OS:
# pyzmq there can pick up /lib64/libstdc++.so.6 and fail with GLIBCXX_3.4.30 (see bots_401176.err).
module load Anaconda3/2024.06

# Ignore ~/.local (bots_401178: NumPy 2 + pandas there broke Anaconda's pyarrow; mixed stacks).
export PYTHONNOUSERSITE=1

# Project location — adjust if you cloned somewhere else
cd /mmfs1/data/home/mgupta/cits4404/cits4404-group-2-1

# Ensure log dir exists
mkdir -p logs

# Verify required packages (module Anaconda ships these; if not, ask support or use a cluster-built env).
python -c "import numpy, pandas, matplotlib, scipy, nbconvert" \
    || { echo "Missing Python deps for this module. Try: module load Anaconda3/2024.06 && python -m pip install --user nbconvert"; exit 1; }

# Execute the notebook in place — outputs get saved into main.ipynb
echo "[$(date)] starting notebook execution"
# Force module Python kernel (notebook metadata may list a machine-local kernel name).
python -m jupyter nbconvert --to notebook --execute --inplace main.ipynb \
    --ExecutePreprocessor.kernel_name=python3 \
    --ExecutePreprocessor.timeout=7200

echo "[$(date)] done"
