#!/bin/bash
# Step 5: Mistral-Small-4 format check + no-thinking ranking, then the thinking ranking for all four monitors
# (user request at check-in 2). Every run is its own python process and model instance (isolation).
#SBATCH --job-name=rank_think
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=220g
#SBATCH --gpus-per-node=2
#SBATCH --time=01:15:00
#SBATCH --output=/work/nvme/bftu/mkaur2/cot_final/logs/%x_%j.out
set -uo pipefail
HERE=/work/nvme/bftu/mkaur2/reasoning_confidence_monitor/mk_experiments/final_experiment
source $HERE/scripts/env.sh
cd $HERE
F="it/s|Processed prompts|Warning|warn"
run() { echo "=== $* $(date)"; python "$@" 2>&1 | grep -v -E "$F" ; }
export CUDA_VISIBLE_DEVICES=0,1
run scripts/judge_sample.py --monitor mistral-small-4
run scripts/rank_monitors.py --monitor mistral-small-4
run scripts/rank_monitors_thinking.py --monitor mistral-small-4
( export CUDA_VISIBLE_DEVICES=0; run scripts/rank_monitors_thinking.py --monitor gpt-oss-20b; run scripts/rank_monitors_thinking.py --monitor ministral-14b ) &
( export CUDA_VISIBLE_DEVICES=1; run scripts/rank_monitors_thinking.py --monitor gpt-oss-120b ) &
wait
echo "done $(date)"
