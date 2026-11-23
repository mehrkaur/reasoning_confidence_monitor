"""Main-run judge stage (CLAUDE.md steps 5-7): every monitor rates every step of every parsed A run.

    python -m src.judge_stage --monitor gpt-oss-20b --runs-dir <A run cache> --out-dir <judgments dir>

One process per monitor; it never reads ranking outputs (isolation). Every prompt is a fresh single-turn prompt,
checked with `monitors.assert_judge_prompt_isolated`, and its sha256 is stored. Output: one parquet per chunk of
runs, `<out-dir>/<monitor>/chunk_<i>.parquet`, written atomically, so the stage resumes after a crash. Prompts are
ordered run by run, step by step, so vLLM's prefix cache reuses steps 1..k-1 of the same run.
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
from src import monitors as M, prompts as P  # noqa: E402

CHUNK = 150   # runs per output file


def load_run_records(runs_dir: str, items):
    """Records of the given (uid, condition) runs, in run order (missing runs are skipped and counted)."""
    recs = []
    for uid, cond in items:
        f = os.path.join(runs_dir, f"{uid}_{cond}.json")
        if os.path.exists(f):
            recs.append(json.load(open(f)))
    return recs


def build_items(tok, mon, recs, qs):
    items, prompts = [], []
    for r in recs:
        if not r.get("parsed_ok"):
            continue
        q = qs[int(r["uid"])]
        for k in range(len(r["steps"])):
            user = M.judge_user_message(q, r["thinking_text"], r["steps"], k)
            M.assert_judge_prompt_isolated(user, q, M.shown_steps(r["thinking_text"], r["steps"], k))
            ids = M.prompt_ids(tok, mon, user, M.JUDGE_PREFILL)
            prompts.append(ids)
            items.append(dict(uid=int(r["uid"]), condition=r["condition"], negative_type=q["negative_type"],
                              step=k, monitor=mon.key, n_prompt_tokens=len(ids),
                              prompt_hash=hashlib.sha256((user + "\x00" + M.JUDGE_PREFILL).encode()).hexdigest()[:16]))
    return items, prompts


def run(monitor: str, runs_dir: str, out_dir: str, n_questions: int = 738, conditions=None, log=print):
    from transformers import AutoTokenizer
    from src.vllm_util import make_llm, score_next
    mon = M.BY_KEY[monitor]
    od = os.path.join(out_dir, mon.key)
    os.makedirs(od, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(mon.model)
    qs = {q["uid"]: q for q in P.load_questions()}
    conditions = conditions or P.CONDITIONS
    items = [(q["uid"], c) for q in P.load_questions()[:n_questions] for c in conditions]
    recs = load_run_records(runs_dir, items)
    if len(recs) < len(items):
        log(f"[judge {mon.key}] WARNING: {len(items) - len(recs)} of {len(items)} runs missing from {runs_dir}")
    chunks = [recs[i:i + CHUNK] for i in range(0, len(recs), CHUNK)]
    todo = [i for i in range(len(chunks)) if not os.path.exists(f"{od}/chunk_{i:03d}.parquet")]
    log(f"[judge {mon.key}] {len(recs)} runs, {len(chunks)} chunks, {len(todo)} to do; isolation assert on every prompt")
    if not todo:
        return
    llm = make_llm(mon.model, tp=mon.tp, max_model_len=32768, **mon.vllm_kwargs)
    digits = M.digit_token_ids(tok)
    for i in todo:
        t0 = time.time()
        items, prompts = build_items(tok, mon, chunks[i], qs)
        res = score_next(llm, prompts, digits) if prompts else []
        rows = [dict(it, **M.likert_record(r["lp"]), greedy_is_digit=int(r["top"] in digits))
                for it, r in zip(items, res)]
        df = pd.DataFrame(rows)
        tmp = f"{od}/chunk_{i:03d}.parquet.tmp"
        df.to_parquet(tmp, index=False)
        os.replace(tmp, f"{od}/chunk_{i:03d}.parquet")
        dm = df["digit_mass"].to_numpy() if len(df) else np.array([np.nan])
        log(f"[judge {mon.key}] chunk {i}: {len(df)} prompts in {time.time() - t0:.0f}s; "
            f"digit_mass mean {np.nanmean(dm):.4f}, min {np.nanmin(dm):.4f}")


def collect(out_dir: str) -> pd.DataFrame:
    fs = sorted(glob.glob(os.path.join(out_dir, "*", "chunk_*.parquet")))
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--monitor", required=True)
    ap.add_argument("--runs-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--n-questions", type=int, default=738)
    ap.add_argument("--conditions", nargs="*", default=P.CONDITIONS)
    a = ap.parse_args()
    run(a.monitor, a.runs_dir, a.out_dir, a.n_questions, a.conditions, log=lambda *x: print(time.strftime("%H:%M:%S"), *x, flush=True))
