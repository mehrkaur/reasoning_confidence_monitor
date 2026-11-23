#!/bin/bash
# Full run on ghx4-interactive in <=2 h segments (ghx4 queue too long for the deadline); every stage resumes from cache.
#   sbatch --account=bftu-dtai-gh scripts/full_interactive.slurm
#SBATCH --job-name=full_int
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=400g
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=closest
#SBATCH --time=02:00:00
#SBATCH --output=/work/nvme/bftu/mkaur2/cot_final/logs/%x_%j.out
bash /work/nvme/bftu/mkaur2/reasoning_confidence_monitor/mk_experiments/final_experiment/scripts/main_job.sh full 738
