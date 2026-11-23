"""A's runs for one shard of (uid, condition) items on the visible GPU, then (optionally) the forced answers on the
same engine. One process per GPU in the main run (CUDA_VISIBLE_DEVICES=i, --shard i --n-shards 4).

  python scripts/agen.py --cache-dir $COT_ROOT/cache/smoke --n-questions 10 [--uids 53 1028] \
      [--shard 0 --n-shards 1] [--forced-dir $COT_ROOT/cache/smoke/forced] [--summary-json path]

Cached runs are never regenerated (src/agen.py). Prints the step-3-style report and the B0 record checks for the
shard, and writes a timings / summary JSON.
"""
import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from src import agen, forced, prompts as P  # noqa: E402


def items_for(qs, conditions):
    return [(q["uid"], c) for q in qs for c in conditions]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--n-questions", type=int, default=738)
    ap.add_argument("--uids", type=int, nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=P.CONDITIONS)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--forced-dir", default=None)
    ap.add_argument("--no-rt-check", action="store_true")
    ap.add_argument("--max-num-seqs", type=int, default=256)
    ap.add_argument("--summary-json", default=None)
    a = ap.parse_args()
    t0 = time.time()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(agen.MODEL)
    qs = P.load_questions()
    qs = [q for q in qs if q["uid"] in set(a.uids)] if a.uids else qs[: a.n_questions]
    items = agen.shard(items_for(qs, a.conditions), a.shard, a.n_shards)
    print(f"[agen.py] shard {a.shard}/{a.n_shards}: {len(items)} items -> {a.cache_dir}", flush=True)
    llm = agen.make_engine(max_num_seqs=a.max_num_seqs)
    t1 = time.time()
    gen = agen.generate(llm, tok, qs, items, a.cache_dir, log=lambda s: print(s, flush=True))
    t2 = time.time()
    # B0 record checks and the step-3 report on this shard
    recs, problems = [], {}
    for u, c in items:
        rec, z, mask = agen.load_run(a.cache_dir, u, c)
        recs.append(rec)
        bad = agen.check_record(tok, rec, z, mask)
        if bad:
            problems[f"{u}_{c}"] = bad
    sys.path.insert(0, os.path.join(HERE, "scripts"))
    from tune_a import report
    rep = report(recs)
    print(rep, flush=True)
    print(f"[agen.py] record checks: {len(recs) - len(problems)}/{len(recs)} OK", flush=True)
    for k, v in list(problems.items())[:20]:
        print("  PROBLEM", k, v, flush=True)
    fa = None
    if a.forced_dir:
        fa = forced.score_runs(llm, tok, a.cache_dir, items, a.forced_dir, rt_check=not a.no_rt_check,
                               log=lambda s: print(s, flush=True))
        print(f"[agen.py] forced: {json.dumps(fa)}", flush=True)
    t3 = time.time()
    summ = dict(shard=a.shard, n_shards=a.n_shards, n_items=len(items), load_sec=round(t1 - t0, 1),
                gen_sec=round(t2 - t1, 1), forced_sec=round(t3 - t2, 1), generation=gen, forced=fa,
                record_problems=problems, report=rep, meta=agen.engine_meta(llm))
    if a.summary_json:
        os.makedirs(os.path.dirname(a.summary_json), exist_ok=True)
        with open(a.summary_json, "w") as f:
            json.dump(summ, f, indent=1)
    print(f"[agen.py] done in {t3 - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
