"""Step 4 development (B3, GPU): HF activations of the cached tuning traces (plus the B0 smoke runs), with the
HF-vs-vLLM fidelity check and its 1-token-shift negative control, file checks and throughput.

  python scripts/dev_act.py

Writes the activations to $COT_ROOT/activations/tuning/<variant>/ and results/step4_dev/activations_summary.json.
Pass criteria (plan section 3.5): 0 missing keys; top-1 agreement >= 99%; median |delta log p| < 0.02 nats; the
shifted control fails; the stored ids match the records.
"""
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))
from src import activations as A, agen  # noqa: E402
from dev_forced_tuning import items_in  # noqa: E402

ROOT = os.environ.get("COT_ROOT", "/work/nvme/bftu/mkaur2/cot_final")
SOURCES = {
    f"{ROOT}/cache/tuning/v9fp_medium_16384": f"{ROOT}/activations/tuning/v9fp_medium_16384",
    f"{ROOT}/cache/tuning/v9_medium_16384": f"{ROOT}/activations/tuning/v9_medium_16384",
    f"{ROOT}/cache/dev_b0": f"{ROOT}/activations/dev_b0",
}


def main():
    import torch
    from transformers import AutoTokenizer
    free = shutil.disk_usage(ROOT).free / 1e12
    print(f"[dev_act] free space under {ROOT}: {free:.2f} TB", flush=True)
    assert free > 1.0, "less than 1 TB free: abort before saving activations"
    tok = AutoTokenizer.from_pretrained(agen.MODEL)
    t0 = time.time()
    model, info = A.load_model("cuda")
    load_sec = time.time() - t0
    print(f"[dev_act] model loaded in {load_sec:.0f}s; loading info: {json.dumps(info, default=str)[:600]}",
          flush=True)
    print(f"[dev_act] GPU memory after load: {torch.cuda.memory_allocated() / 2**30:.1f} GiB", flush=True)
    out = dict(load_sec=round(load_sec, 1), loading_info=info, layers=A.LAYERS, sources={})
    for cdir, adir in SOURCES.items():
        if not os.path.isdir(cdir):
            continue
        items = items_in(cdir)
        s = A.extract(model, tok, cdir, items, adir, log=lambda x: print(x, flush=True))
        fids = A.load_fidelity(adir, items)
        if fids:
            s.update({"all_" + k: v for k, v in A.fidelity_summary(fids).items()})
        rng = np.random.default_rng(0)
        spot = [items[i] for i in rng.choice(len(items), min(5, len(items)), replace=False)]
        s["file_check_problems"] = {f"{u}_{c}": A.check_file(tok, cdir, adir, u, c) for u, c in spot}
        s["disk_gb"] = round(sum(os.path.getsize(os.path.join(adir, f)) for f in os.listdir(adir)) / 1e9, 2)
        s["peak_gpu_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 1)
        out["sources"][os.path.basename(cdir.rstrip("/"))] = s
        print(json.dumps(s, default=str), flush=True)
    od = os.path.join(HERE, "results/step4_dev")
    os.makedirs(od, exist_ok=True)
    json.dump(out, open(os.path.join(od, "activations_summary.json"), "w"), indent=1, default=str)
    print("[dev_act] done", flush=True)


if __name__ == "__main__":
    main()
