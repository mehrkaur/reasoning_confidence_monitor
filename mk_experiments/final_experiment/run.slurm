#!/bin/bash
# Main run of the final experiment on one ghx4 node (4 GH200).
#
# Slurm copies this script at submission, so it is only a thin wrapper. At start time it runs
# scripts/main_job.sh from the repo, which is edited until the job starts. The pipeline itself (the papermill
# notebook, the ranking processes) lives there.
#
# Guard: the job runs only once $COT_ROOT/READY_<TAG> exists. That file is created after the smoke test passes.
# If the job starts earlier (the queue moved faster than estimated), it waits at most WAIT_MIN minutes for the
# file, then exits 1. The dependent retry job then queues, and nothing half-built ever runs.
#
#   MAIN=$(sbatch --parsable --account=bftu-dtai-gh --export=ALL,TAG=full run.slurm)
#   sbatch --account=bftu-dtai-gh --dependency=afternotok:$MAIN --kill-on-invalid-dep=yes --export=ALL,TAG=full run.slurm
#SBATCH --job-name=cot_final
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=400g
#SBATCH --gpus-per-node=4
#SBATCH --gpu-bind=closest
#SBATCH --time=06:00:00
#SBATCH --output=/work/nvme/bftu/mkaur2/cot_final/logs/%x_%j.out
set -uo pipefail
TAG=${TAG:-full}
WAIT_MIN=${WAIT_MIN:-30}
COT_ROOT=/work/nvme/bftu/mkaur2/cot_final
FE=/work/nvme/bftu/mkaur2/reasoning_confidence_monitor/mk_experiments/final_experiment
echo "job $SLURM_JOB_ID on $(hostname) | TAG=$TAG | $(date)"
for i in $(seq 1 "$WAIT_MIN"); do
  [ -f "$COT_ROOT/READY_$TAG" ] && break
  echo "waiting for $COT_ROOT/READY_$TAG ($i/$WAIT_MIN min)"; sleep 60
done
if [ ! -f "$COT_ROOT/READY_$TAG" ]; then
  echo "not ready after $WAIT_MIN min; exiting so the retry job queues instead"; exit 1
fi
exec bash "$FE/scripts/main_job.sh" "$TAG"
