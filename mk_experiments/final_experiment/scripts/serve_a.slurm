#!/bin/bash
# Development only (step 3 prompt tuning): serve A with vLLM's OpenAI-compatible server on one GH200 of the
# interactive partition, so prompt variants can be tried from the login node without reloading the model.
#   sbatch --account=bftu-dtai-gh scripts/serve_a.slurm
# The server's address is written to $ROOT/logs/serve_a.addr once it is up.
#SBATCH --job-name=serve_a
#SBATCH --partition=ghx4-interactive
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=120g
#SBATCH --gpus-per-node=1
#SBATCH --time=01:55:00
#SBATCH --output=/work/nvme/bftu/mkaur2/cot_final/logs/%x_%j.out
set -euo pipefail
ROOT=/work/nvme/bftu/mkaur2/cot_final
MODEL=${MODEL:-Qwen/Qwen3.8-27B}
PORT=${PORT:-8711}
source /work/nvme/bftu/mkaur2/reasoning_confidence_monitor/mk_experiments/final_experiment/scripts/env.sh
echo "$(hostname):$PORT" > "$ROOT/logs/serve_a.addr"
nvidia-smi --query-gpu=name,memory.total --format=csv
# --max-logprobs 20: the top-20 we record. --language-model-only: A's checkpoint is image-text; we use text only.
# Raw logprobs (before temperature / top-k / top-p) are vLLM's default logprobs mode; set it explicitly.
vllm serve "$MODEL" --host 0.0.0.0 --port "$PORT" --dtype bfloat16 --max-model-len 40960 \
  --max-logprobs 20 --logprobs-mode raw_logprobs --enable-prefix-caching --gpu-memory-utilization 0.90 \
  --language-model-only --max-num-seqs 256 --seed 0 ${EXTRA_ARGS:-}
