"""Step 5 format check: does each monitor put its probability on the rating digit (digit_mass > 0.9)?

  python scripts/judge_sample.py --monitor gpt-oss-20b

Rates every step of the cached tuning traces (approved prompt v9fp; 90 runs, ~570 steps) with the judge prompt.
A separate process from the ranking (never run in the same python process). Writes results/judge_sample/<key>.json.
"""
import argparse, glob, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from src import monitors as M, prompts as P  # noqa: E402

ROOT = os.environ.get("COT_ROOT", "/work/nvme/bftu/mkaur2/cot_final")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--monitor", required=True)
    ap.add_argument("--traces", default=f"{ROOT}/cache/tuning/v9fp_medium_16384")
    a = ap.parse_args()
    mon = M.BY_KEY[a.monitor]
    from transformers import AutoTokenizer
    from src.vllm_util import make_llm, score_next
    tok = AutoTokenizer.from_pretrained(mon.model)
    qs = {q["uid"]: q for q in P.load_questions()}
    items, prompts = [], []
    for f in sorted(glob.glob(f"{a.traces}/*_*.json")):
        r = json.load(open(f))
        if not r["parsed_ok"]:
            continue
        q = qs[r["uid"]]
        for k in range(len(r["steps"])):
            u = M.judge_user_message(q, r["thinking_text"], r["steps"], k)
            M.assert_judge_prompt_isolated(u, q, M.shown_steps(r["thinking_text"], r["steps"], k))
            prompts.append(M.prompt_ids(tok, mon, u, M.JUDGE_PREFILL))
            items.append((r["uid"], r["condition"], k, int(r["is_correct"])))
    print(f"isolation assert passed on {len(prompts)} judge prompts", flush=True)
    t0 = time.time()
    llm = make_llm(mon.model, tp=mon.tp, max_model_len=32768, **mon.vllm_kwargs)
    t1 = time.time()
    res = score_next(llm, prompts, M.digit_token_ids(tok))
    t2 = time.time()
    recs = [dict(uid=u, condition=c, step=k, is_correct=y, **M.likert_record(r["lp"]),
                 greedy_is_digit=int(r["top"] in M.digit_token_ids(tok)))
            for (u, c, k, y), r in zip(items, res)]
    dm = np.array([r["digit_mass"] for r in recs])
    ch = np.array([r["choice"] for r in recs])
    wm = np.array([r["wmean"] for r in recs])
    y = np.array([r["is_correct"] for r in recs])
    summ = dict(monitor=mon.key, n_prompts=len(recs), digit_mass_mean=float(dm.mean()),
                digit_mass_p05=float(np.percentile(dm, 5)), share_digit_mass_gt_0_9=float((dm > 0.9).mean()),
                greedy_is_digit=float(np.mean([r["greedy_is_digit"] for r in recs])),
                choice_counts={str(d): int((ch == d).sum()) for d in range(1, 6)},
                wmean_mean=float(wm.mean()), wmean_sd=float(wm.std()),
                wmean_correct=float(wm[y == 1].mean()) if (y == 1).any() else None,
                wmean_wrong=float(wm[y == 0].mean()) if (y == 0).any() else None,
                load_sec=round(t1 - t0, 1), score_sec=round(t2 - t1, 1),
                mean_prompt_tokens=float(np.mean([len(p) for p in prompts])))
    os.makedirs(os.path.join(HERE, "results/judge_sample"), exist_ok=True)
    json.dump({"summary": summ, "rows": recs}, open(os.path.join(HERE, f"results/judge_sample/{mon.key}.json"), "w"))
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
