"""HF activations (8 candidate layers, every token) + the HF-vs-vLLM fidelity check for one shard of the cached
runs, on the visible GPU. Run after A's generation (the vLLM engines must have exited). One process per GPU.

  python scripts/act.py --cache-dir $COT_ROOT/cache/full --act-dir $COT_ROOT/activations/full \
      [--n-questions 738] [--shard 0 --n-shards 4] [--summary-json path]

Existing activation files are skipped (resume). Aborts if less than 1 TB is free.
"""
import argparse
import json
import os
import shutil
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from src import activations as A, agen, prompts as P  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--act-dir", required=True)
    ap.add_argument("--n-questions", type=int, default=738)
    ap.add_argument("--conditions", nargs="*", default=P.CONDITIONS)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--summary-json", default=None)
    a = ap.parse_args()
    free = shutil.disk_usage(a.act_dir if os.path.exists(a.act_dir) else os.path.dirname(a.act_dir)).free / 1e12
    assert free > 1.0, f"only {free:.2f} TB free: not saving activations"
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(agen.MODEL)
    qs = P.load_questions()[: a.n_questions]
    items = agen.shard([(q["uid"], c) for q in qs for c in a.conditions], a.shard, a.n_shards)
    items = [(u, c) for u, c in items if agen.is_done(a.cache_dir, u, c)]
    t0 = time.time()
    model, info = A.load_model("cuda")
    load_sec = time.time() - t0
    print(f"[act.py] shard {a.shard}/{a.n_shards}: {len(items)} runs; model loaded in {load_sec:.0f}s", flush=True)
    s = A.extract(model, tok, a.cache_dir, items, a.act_dir, log=lambda x: print(x, flush=True))
    s.update(load_sec=round(load_sec, 1), shard=a.shard, n_shards=a.n_shards, free_tb_before=round(free, 2),
             missing_keys=info.get("missing_keys"))
    if a.summary_json:
        os.makedirs(os.path.dirname(a.summary_json), exist_ok=True)
        json.dump(s, open(a.summary_json, "w"), indent=1, default=str)
    print(json.dumps(s, default=str), flush=True)


if __name__ == "__main__":
    main()
