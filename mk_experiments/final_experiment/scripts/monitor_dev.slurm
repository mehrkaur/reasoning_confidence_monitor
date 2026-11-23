#!/bin/bash
# Step 5 development: for each monitor, (1) the judge-format check on the cached tuning traces and (2) the strength
# ranking. Each is its own python process with its own model instance (isolation, CLAUDE.md step 5).
#   sbatch --account=bftu-dtai-gh scripts/monitor_dev.slurm
#SBATCH --job-name=monitor_dev
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200g
#SBATCH --gpus-per-node=2
#SBATCH --time=01:30:00
#SBATCH --output=/work/nvme/bftu/mkaur2/cot_final/logs/%x_%j.out
set -uo pipefail
HERE=/work/nvme/bftu/mkaur2/reasoning_confidence_monitor/mk_experiments/final_experiment
source $HERE/scripts/env.sh
cd $HERE
nvidia-smi --query-gpu=name,memory.total --format=csv
for M in ${MONITORS:-gpt-oss-20b ministral-14b gpt-oss-120b mistral-small-4}; do
  if [ "$M" = mistral-small-4 ]; then export CUDA_VISIBLE_DEVICES=0,1; else export CUDA_VISIBLE_DEVICES=0; fi
  echo "=== $M judge sample $(date)"; python scripts/judge_sample.py --monitor $M 2>&1 | grep -v -E "it/s|Processed prompts|Warning|warn"
  echo "=== $M ranking $(date)";      python scripts/rank_monitors.py --monitor $M 2>&1 | grep -v -E "it/s|Processed prompts|Warning|warn"
done
echo "done $(date)"
