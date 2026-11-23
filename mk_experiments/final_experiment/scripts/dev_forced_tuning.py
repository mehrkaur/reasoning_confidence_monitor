"""Step 4 development (B2, GPU): forced answers at every step end of the cached tuning traces, then the plan's
section 4.4 checks.

  python scripts/dev_forced_tuning.py            # GPU: score (cached per run), then check
  python scripts/dev_forced_tuning.py --check    # CPU: checks only, on the cached forced answers

Checks (written to results/step4_dev/forced_checks.json):
- last step vs the letter distribution recorded at A's own answer position (pre-filled-reply runs): argmax
  agreement 100% and |delta p_final| < 0.01;
- free-reply runs (v9): last-step forced letter vs the letter of the free reply;
- median fa_letter_mass > 0.99, steps below 0.5 flagged; the RT pass's missing-letter rate;
- exact vs RT-faithful distributions within 1e-3 when all four letters are in the top-20.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from src import agen, forced, prompts as P  # noqa: E402

ROOT = os.environ.get("COT_ROOT", "/work/nvme/bftu/mkaur2/cot_final")
SOURCES = {  # cache dir -> forced out dir
    f"{ROOT}/cache/tuning/v9fp_medium_16384": f"{ROOT}/cache/tuning_forced/v9fp_medium_16384",
    f"{ROOT}/cache/tuning/v9_medium_16384": f"{ROOT}/cache/tuning_forced/v9_medium_16384",
}


def items_in(d):
    out = []
    for f in sorted(glob.glob(f"{d}/*_*.json")):
        b = os.path.basename(f)[:-5]
        if b == "variant" or b.endswith(".forced"):
            continue
        u, c = b.split("_", 1)
        out.append((int(u), c))
    return out


def checks(tok, sources):
    import pandas as pd
    out = {}
    frames = []
    for cdir, fdir in sources.items():
        items = items_in(cdir)
        df = forced.steps_frame(tok, cdir, items, fdir)
        df["source"] = os.path.basename(cdir.rstrip("/"))
        # last-step comparison against the run's own answer
        last_rows = []
        for u, c in items:
            rec, z, _ = agen.load_run(cdir, u, c)
            if not rec["parsed_ok"]:
                continue
            d = df[(df.uid == u) & (df.condition == c)]
            if not len(d):
                continue
            last = d[d.step == d.step.max()].iloc[0]
            p_fa = np.array([last[f"fa_p{l}"] for l in P.LETTERS])
            p_rec = forced.recorded_answer_dist(tok, rec, z)
            row = dict(uid=u, condition=c, answer=rec["answer"], fa_top=last.fa_top)
            if p_rec is not None:
                ai = P.LETTERS.index(rec["answer"])
                row.update(rec_top=P.LETTERS[int(np.argmax(p_rec))], d_p_final=float(abs(p_fa[ai] - p_rec[ai])),
                           d_p_max=float(np.abs(p_fa - p_rec).max()))
            last_rows.append(row)
        L = pd.DataFrame(last_rows)
        s = dict(n_runs=len(items), n_steps=int(len(df)),
                 letter_mass_median=float(df.fa_letter_mass.median()),
                 letter_mass_p01=float(df.fa_letter_mass.quantile(0.01)),
                 letter_mass_min=float(df.fa_letter_mass.min()),
                 n_steps_mass_below_0_5=int((df.fa_letter_mass < 0.5).sum()),
                 steps_mass_below_0_5=df[df.fa_letter_mass < 0.5][["uid", "condition", "step", "fa_letter_mass"]]
                 .head(20).to_dict("records"),
                 greedy_is_letter=float(df.fa_greedy_is_letter.mean()),
                 n_all_missing=int(df.fa_all_missing.sum()),
                 last_step_fa_top_eq_answer=float((L.fa_top == L.answer).mean()) if len(L) else None)
        if "fa_n_letters_top20" in df:
            full = df[df.fa_n_letters_top20 == 4]
            dd = np.abs(full[[f"fa_p{l}" for l in P.LETTERS]].to_numpy() -
                        full[[f"fa_rt_p{l}" for l in P.LETTERS]].to_numpy()).max(1)
            s.update(rt_share_steps_letter_missing=float((df.fa_n_letters_top20 < 4).mean()),
                     rt_share_steps_all_missing=float((df.fa_n_letters_top20 == 0).mean()),
                     rt_letters_present_counts=df.fa_n_letters_top20.value_counts().sort_index().to_dict(),
                     exact_vs_rt_max_abs_diff_when_4_present=float(dd.max()) if len(dd) else None,
                     exact_vs_rt_share_within_1e3=float((dd <= 1e-3).mean()) if len(dd) else None,
                     rt_other_letter_ids=int(df.fa_rt_other_letter_ids.sum()),
                     rt_top_eq_exact_top=float((df.fa_rt_top == df.fa_top).mean()))
        if len(L) and "d_p_final" in L:
            Lp = L.dropna(subset=["d_p_final"])
            s.update(n_prefilled_runs=int(len(Lp)), last_step_argmax_agree=float((Lp.rec_top == Lp.fa_top).mean()),
                     last_step_d_p_final_max=float(Lp.d_p_final.max()),
                     last_step_d_p_final_median=float(Lp.d_p_final.median()),
                     last_step_d_p_max_max=float(Lp.d_p_max.max()))
        out[os.path.basename(cdir.rstrip("/"))] = s
        frames.append(df)
    return out, pd.concat(frames, ignore_index=True)


def resume_test(llm, tok, cache_dir=f"{ROOT}/cache/dev_b0", n=2):
    """B0: a run whose thinking finished before a crash resumes at the reply phase from its .p1.npz (same thinking
    tokens, same seed); complete runs are never regenerated."""
    import shutil
    items = items_in(cache_dir)[:n]
    qs = P.load_questions()
    bak = os.path.join(cache_dir, "resume_backup")
    os.makedirs(bak, exist_ok=True)
    before = {}
    for u, c in items:
        rec, z, mask = agen.load_run(cache_dir, u, c)
        n1 = rec["n_think_tokens"]
        ids = z["gen_ids"][:n1]
        p = agen.paths(cache_dir, u, c)
        agen._atomic_npz(p["p1"], finish1=np.array(rec["finish_reason_think"]), sec_think=np.array(rec["sec_think"]),
                         ids=ids, sampled_lp=z["sampled_lp"][:n1], top_ids=z["top_ids"][:n1], top_lps=z["top_lps"][:n1],
                         tok_conf=z["tok_conf"][:n1].astype(np.float64),
                         in_top=np.any(z["top_ids"][:n1] == ids[:, None], 1))
        for k in ("json", "npz", "mask"):
            shutil.move(p[k], os.path.join(bak, os.path.basename(p[k])))
        before[(u, c)] = (rec, z)
    s = agen.generate(llm, tok, qs, items, cache_dir, log=lambda x: print(x, flush=True))
    res = dict(summary=s, runs={})
    for (u, c), (rec0, z0) in before.items():
        rec, z, mask = agen.load_run(cache_dir, u, c)
        n1 = rec0["n_think_tokens"]
        res["runs"][f"{u}_{c}"] = dict(
            p1_removed=not os.path.exists(agen.paths(cache_dir, u, c)["p1"]),
            same_thinking=bool(np.array_equal(z["gen_ids"][: n1 + 3], z0["gen_ids"][: n1 + 3])),
            same_steps=rec["steps"] == rec0["steps"], answer_before=rec0["answer"], answer_after=rec["answer"],
            checks=agen.check_record(tok, rec, z, mask))
    s2 = agen.generate(llm, tok, qs, items_in(cache_dir), cache_dir, log=lambda x: print(x, flush=True))
    res["second_call_all_cached"] = s2["n_cached"] == s2["n_items"] and s2["n_thinking"] == 0
    res["resumed_count_ok"] = s["n_resumed"] == len(items) and s["n_thinking"] == 0
    print("[resume_test]", json.dumps(res, default=str), flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="checks only (CPU)")
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(agen.MODEL)
    timing = {}
    if not a.check:
        t0 = time.time()
        llm = agen.make_engine()
        timing["engine_load_sec"] = round(time.time() - t0, 1)
        if os.path.isdir(f"{ROOT}/cache/dev_b0"):
            timing["resume_test"] = resume_test(llm, tok)
        for cdir, fdir in SOURCES.items():
            s = forced.score_runs(llm, tok, cdir, items_in(cdir), fdir, log=lambda x: print(x, flush=True))
            timing[os.path.basename(cdir)] = s
            print(json.dumps(s), flush=True)
    res, df = checks(tok, SOURCES)
    res["timing"] = timing
    od = os.path.join(HERE, "results/step4_dev")
    os.makedirs(od, exist_ok=True)
    path = os.path.join(od, "forced_checks.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    if not timing and "timing" in old:
        res["timing"] = old["timing"]
    json.dump(res, open(path, "w"), indent=1, default=str)
    df.to_parquet(f"{ROOT}/cache/tuning_forced/forced_steps_tuning.parquet")
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
