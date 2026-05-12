#!/bin/bash
#SBATCH --job-name=cits4404_bots
#SBATCH --partition=cpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=logs/bots_%j.out
#SBATCH --error=logs/bots_%j.err

# CITS4404 Group 2 — full notebook run.
# Pure numpy/pandas/matplotlib + scipy.stats. CPU only — no GPU needed.
# Full run takes ~60-75 min (5 algos × 5 seeds for simple/composite/MACD).

set -euo pipefail

# Load Anaconda
module load Anaconda3/2024.06

# Activate environment (reusing your existing one; verify it has scipy)
conda activate /mmfs1/data/scratch/pmc066/mgupta/conda_envs/lm_poly

# Project location — adjust if you cloned somewhere else
cd /mmfs1/data/home/mgupta/cits4404-group-2

# Ensure log dir exists
mkdir -p logs

# Verify required packages are present (fail fast if env is wrong)
python -c "import numpy, pandas, matplotlib, scipy, nbconvert" \
    || { echo "Missing deps. Run: pip install -r requirements.txt"; exit 1; }

# Execute the notebook in place — outputs get saved into main.ipynb
echo "[$(date)] starting notebook execution"
jupyter nbconvert --to notebook --execute --inplace main.ipynb \
    --ExecutePreprocessor.timeout=900

echo "[$(date)] done"
