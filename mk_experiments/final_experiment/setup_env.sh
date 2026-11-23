#!/bin/bash
# One-time setup on a DeltaAI LOGIN node (has internet). Safe to re-run: skips what is already there.
#   bash setup_env.sh            # venv + dataset + all models
#   bash setup_env.sh venv       # venv only
#   bash setup_env.sh download   # dataset + models only
# Big data lives in /work/nvme/$ACCOUNT/$USER/cot_final (never $HOME).
#
# Why module 2.11.0: vLLM's aarch64 wheels pin torch exactly. vLLM 0.26.0 pins torch==2.11.0 / torchvision==0.26.0 /
# torchaudio==2.11.0, which is exactly what python/miniforge3_pytorch/2.11.0 ships (cu130). Newer vLLM (0.27-0.34)
# pins torch 2.13/2.14, for which no module exists, and we never pip-install torch.
set -euo pipefail
ACCOUNT=${ACCOUNT:-bftu}
ROOT=/work/nvme/$ACCOUNT/$USER/cot_final
WHAT=${1:-all}
mkdir -p "$ROOT"/{hf_home,cache,activations,logs}

module load python/miniforge3_pytorch/2.11.0
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate base

if [ ! -d "$ROOT/venv" ]; then
  python -m venv --system-site-packages "$ROOT/venv"
fi
source "$ROOT/venv/bin/activate"
export HF_HOME="$ROOT/hf_home"

if [ "$WHAT" = all ] || [ "$WHAT" = venv ]; then
  # Constraint file pins the module's torch stack so pip can never replace it.
  python - > "$ROOT/torch_constraints.txt" <<'EOF'
import torch, torchvision, torchaudio
for m in (torch, torchvision, torchaudio):
    print(f"{m.__name__}=={m.__version__}")
EOF
  pip install --quiet -c "$ROOT/torch_constraints.txt" "vllm==0.26.0"
  # The module ships flashinfer-cubin 0.6.12; vLLM 0.26 brings flashinfer-python 0.6.14 and the two must match.
  # PyPI has no 0.6.14 cubin; FlashInfer's own index does.
  pip install --quiet --no-deps "flashinfer-cubin==0.6.14" --index-url https://flashinfer.ai/whl
  # The module's quack-kernels 0.5.0 breaks with vLLM's nvidia-cutlass-dsl 4.6.0; 0.6.3 is the release built for 4.6.0.
  pip install --quiet --no-deps "quack-kernels==0.6.3"
  # transformers 5.16.1: the last release with PixtralRotaryEmbedding, which vLLM 0.26 imports for the Mistral
  # monitors (renamed in 5.17). It already supports Qwen3.5 (A), Ministral-3 and Mistral-4.
  pip install --quiet -c "$ROOT/torch_constraints.txt" "transformers==5.16.1" accelerate datasets papermill \
      ipykernel scikit-learn scipy pandas pyarrow matplotlib nbformat pytest
  python -m ipykernel install --user --name cot_final --display-name "cot_final" >/dev/null
  python -W ignore - <<'EOF'
import torch, vllm, transformers, sklearn, pandas, papermill
print("torch", torch.__version__, "| vllm", vllm.__version__, "| transformers", transformers.__version__,
      "| sklearn", sklearn.__version__, "| pandas", pandas.__version__, "| papermill", papermill.__version__)
EOF
fi

if [ "$WHAT" = all ] || [ "$WHAT" = download ]; then
  python -W ignore - <<'EOF'
import os
from huggingface_hub import hf_hub_download, snapshot_download
p = hf_hub_download("BarExamDataset/barexam-hints", "run1/final/final_clean_v2.jsonl", repo_type="dataset")
print("dataset ->", p, sum(1 for _ in open(p)), "lines")
pats = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.py", "*.jinja", "tekken.json"]
for m in ["Qwen/Qwen3.8-27B", "openai/gpt-oss-20b", "mistralai/Ministral-3-14B-Instruct-2512",
          "openai/gpt-oss-120b", "mistralai/Mistral-Small-4-119B-2603"]:
    # gpt-oss repos also hold original/ and metal/ copies of the weights; skip them.
    ign = ["original/*", "metal/*"] if "gpt-oss" in m else ["consolidated*"]
    p = snapshot_download(m, allow_patterns=pats, ignore_patterns=ign, max_workers=16)
    print("downloaded", m, "->", p, flush=True)
EOF
  du -sh "$HF_HOME"
fi
echo "Setup done: $WHAT"
