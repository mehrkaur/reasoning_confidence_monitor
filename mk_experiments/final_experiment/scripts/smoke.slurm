#!/bin/bash
# Smoke test (CLAUDE.md step 6): the whole notebook end to end on 10 questions x 3 conditions, its own cache.
#   sbatch --account=bftu-dtai-gh scripts/smoke.slurm
#SBATCH --job-name=smoke
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400g
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=closest
#SBATCH --time=01:30:00
#SBATCH --output=/work/nvme/bftu/mkaur2/cot_final/logs/%x_%j.out
bash /work/nvme/bftu/mkaur2/reasoning_confidence_monitor/mk_experiments/final_experiment/scripts/main_job.sh smoke ${N_SMOKE:-10}
