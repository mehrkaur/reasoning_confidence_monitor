#!/bin/bash
# Runs cot_confidence_scaled.ipynb with papermill on 1 GH200 (1 H100 GPU + 32 Grace cores).
# Submit FROM THIS FOLDER (after `bash setup_env.sh`). The account, time limit and run size are given on the command line:
#   sbatch --account=<account> --time=04:00:00 --export=ALL,N_TRAIN=1000,TAG=n1000 run.slurm
# Smoke test (interactive partition, small sizes):
#   sbatch --account=<account> --partition=ghx4-interactive --time=00:45:00 \
#          --export=ALL,N_TRAIN=40,LINEUP_N=16,TAG=smoke run.slurm
#SBATCH --job-name=cot_scale
#SBATCH --partition=ghx4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=100g
#SBATCH --gpus-per-node=1
#SBATCH --gpu-bind=verbose,closest
#SBATCH --output=logs/%x_%j.out
set -euo pipefail

N_TRAIN=${N_TRAIN:-1000}
LINEUP_N=${LINEUP_N:-250}
TAG=${TAG:-n${N_TRAIN}}
HERE="$SLURM_SUBMIT_DIR"

module load python/miniforge3_pytorch
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate base
source "$HERE/venv/bin/activate"

export HF_HOME="$HERE/hf_home" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONPATH="$HERE${PYTHONPATH:+:$PYTHONPATH}"

# Each TAG gets its own folder with cache/ and results/. Runs share A's cache via a symlink, so a smoke test never
# mixes into the real results, but the n1000 and n2000 runs reuse each other's A runs and monitor scores.
RUN="$HERE/runs/$TAG"
mkdir -p "$RUN" "$HERE/shared_cache"
if [ "$TAG" != "smoke" ] && [ ! -e "$RUN/cache" ]; then ln -s "$HERE/shared_cache" "$RUN/cache"; fi
cd "$RUN"

echo "job $SLURM_JOB_ID on $(hostname) | TAG=$TAG N_TRAIN=$N_TRAIN LINEUP_N=$LINEUP_N | $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv
python -c "import torch; assert torch.cuda.is_available(), 'no CUDA'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"

srun papermill "$HERE/cot_confidence_scaled.ipynb" "$RUN/cot_confidence_scaled_${TAG}.ipynb" \
  -k python3 --log-output --cwd "$RUN" \
  -p N_TRAIN "$N_TRAIN" -p LINEUP_N "$LINEUP_N" -p DATA_DIR "$HERE/data"

echo "finished $(date)"
