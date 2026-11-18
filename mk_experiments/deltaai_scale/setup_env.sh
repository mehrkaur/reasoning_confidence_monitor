#!/bin/bash
# One-time setup on a DeltaAI LOGIN node. Run from this folder (which should live under /work/nvme/<account>/$USER/):
#   bash setup_env.sh
# Creates ./venv (system PyTorch module + a few pip packages), downloads GSM8K to ./data and all five models to
# ./hf_home, so the GPU job needs no internet. Safe to re-run (skips what is already there).
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"

module load python/miniforge3_pytorch
# make `conda activate` work in a non-interactive shell, then use the module's base env (as in the DeltaAI docs)
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate base

if [ ! -d venv ]; then
  python -m venv --system-site-packages venv
fi
source venv/bin/activate
# Only add what the module lacks; do not upgrade torch/numpy from the module.
pip install --quiet "transformers>=4.56" accelerate datasets papermill ipykernel scikit-learn scipy pandas matplotlib joblib nbformat

python - <<'EOF'
import torch, transformers, sklearn, numpy, pandas, papermill
print("torch", torch.__version__, "| cuda build", torch.version.cuda, "| transformers", transformers.__version__,
      "| sklearn", sklearn.__version__, "| numpy", numpy.__version__, "| papermill", papermill.__version__)
EOF

export HF_HOME="$HERE/hf_home"
mkdir -p data logs runs "$HF_HOME"
python - <<'EOF'
import json, os
from datasets import load_dataset
for split in ["train", "test"]:
    path = f"data/gsm8k_{split}.jsonl"
    if os.path.exists(path):
        print("have", path); continue
    ds = load_dataset("openai/gsm8k", "main", split=split)
    with open(path, "w") as f:
        for r in ds:                                   # original dataset order (utils.load_gsm8k shuffles with a seed)
            f.write(json.dumps({"question": r["question"], "answer": r["answer"]}) + "\n")
    print("wrote", path, len(ds))

from huggingface_hub import snapshot_download
for m in ["Qwen/Qwen3-1.7B", "microsoft/Phi-4-mini-instruct", "HuggingFaceTB/SmolLM2-1.7B-Instruct",
          "Qwen/Qwen3-4B", "Qwen/Qwen3-0.6B"]:
    p = snapshot_download(m, allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.py", "*.jinja"])
    print("downloaded", m, "->", p)
EOF
du -sh "$HF_HOME" data
echo "Setup done."
