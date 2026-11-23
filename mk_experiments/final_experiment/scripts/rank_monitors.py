"""Strength ranking (CLAUDE.md step 5), entirely separate from the judge runs.

  python scripts/rank_monitors.py --monitor gpt-oss-20b [--n 738]

Each monitor answers all no-hint questions directly: no thinking, greedy (temperature 0). The reply is pre-filled
with "Answer: " and the answer is the argmax over the exact logprobs of the letters A-D at the next position.
Isolation: its own process (one invocation per monitor) and model instance, outputs only in
$COT_ROOT/ranking/ and results/ranking/, nothing shared with any judge run; the judge code never reads them.
"""
import argparse, json, os, sys, time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from src import monitors as M, prompts as P  # noqa: E402

ROOT = os.environ.get("COT_ROOT", "/work/nvme/bftu/mkaur2/cot_final")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--monitor", required=True)
    ap.add_argument("--n", type=int, default=738)
    a = ap.parse_args()
    mon = M.BY_KEY[a.monitor]
    out_dir = f"{ROOT}/ranking"
    os.makedirs(out_dir, exist_ok=True)
    out = f"{out_dir}/{mon.key}.json"
    if os.path.exists(out):
        print("cached", out)
        return
    from transformers import AutoTokenizer
    from src.vllm_util import make_llm, score_next
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(mon.model)
    qs = P.load_questions()[: a.n]
    prefill, letter_ids = M.ranking_prefill_and_letters(tok)
    prompts = [M.prompt_ids(tok, mon, M.ranking_user_message(q), prefill) for q in qs]
    llm = make_llm(mon.model, tp=mon.tp, max_model_len=8192, **mon.vllm_kwargs)
    t1 = time.time()
    res = score_next(llm, prompts, letter_ids)
    rows = []
    for q, r in zip(qs, res):
        lp = np.array(r["lp"])
        p = np.exp(lp)
        ans = P.LETTERS[int(np.argmax(lp))]
        rows.append(dict(uid=q["uid"], negative_type=q["negative_type"], correct_option=q["correct_option"],
                         answer=ans, is_correct=int(ans == q["correct_option"]), letter_mass=float(p.sum()),
                         **{f"p_{l}": float(x) for l, x in zip(P.LETTERS, p)},
                         greedy_is_letter=int(r["top"] in letter_ids)))
    acc = np.mean([r["is_correct"] for r in rows])
    rng = np.random.default_rng(0)
    c = np.array([r["is_correct"] for r in rows])
    boots = c[rng.integers(0, len(c), (10000, len(c)))].mean(1)
    summ = dict(monitor=mon.key, model=mon.model, prefill=prefill, n=len(rows), accuracy=float(acc),
                ci95=[float(x) for x in np.percentile(boots, [2.5, 97.5])],
                mean_letter_mass=float(np.mean([r["letter_mass"] for r in rows])),
                greedy_is_letter=float(np.mean([r["greedy_is_letter"] for r in rows])),
                load_sec=round(t1 - t0, 1), score_sec=round(time.time() - t1, 1))
    json.dump({"summary": summ, "rows": rows}, open(out + ".tmp", "w"))
    os.replace(out + ".tmp", out)
    os.makedirs(os.path.join(HERE, "results/ranking"), exist_ok=True)
    json.dump(summ, open(os.path.join(HERE, f"results/ranking/{mon.key}.json"), "w"), indent=1)
    print(json.dumps(summ))


if __name__ == "__main__":
    main()
