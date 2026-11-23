#!/bin/bash
# The pipeline, called by run.slurm (main run, TAG=full) or scripts/smoke.slurm (TAG=smoke) at job start.
#   bash scripts/main_job.sh <TAG> [N_QUESTIONS]
# 1. papermill runs final_experiment.ipynb (every stage cached, resumes);
# 2. the strength ranking for any monitor not yet ranked, each in its own process with its own model instance
#    (never shares a process, cache or prompt with the judges; outputs in $COT_ROOT/ranking*/).
set -uo pipefail
TAG=${1:-full}
NQ=${2:-738}
FE=/work/nvme/bftu/mkaur2/reasoning_confidence_monitor/mk_experiments/final_experiment
source "$FE/scripts/env.sh"
cd "$FE"
RUN="$COT_ROOT/runs/$TAG"; mkdir -p "$RUN"
echo "main_job TAG=$TAG N_QUESTIONS=$NQ on $(hostname) $(date)"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
df -h /work/nvme/bftu | tail -1
papermill final_experiment.ipynb "$RUN/final_experiment_$TAG.ipynb" -k python3 --log-output --cwd "$FE" \
  -p TAG "$TAG" -p N_QUESTIONS "$NQ"
NB=$?
echo "papermill exit $NB $(date)"
if [ "$TAG" = full ]; then
  for M in gpt-oss-20b gpt-oss-120b ministral-14b mistral-small-4; do
    if [ "$M" = mistral-small-4 ]; then export CUDA_VISIBLE_DEVICES=0,1; else export CUDA_VISIBLE_DEVICES=0; fi
    python scripts/rank_monitors.py --monitor $M 2>&1 | grep -E "^\{|cached|Error" ; done
fi
echo "main_job done $(date)"; exit $NB
