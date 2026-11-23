"""Does the final-reply pre-fill change A's answer? (User request at check-in 1.)

Paired test with the thinking held fixed. For each prompt-only run (variant v9: A writes its reply freely after
</think>), take A's own generated tokens up to and including </think>, append "\\n\\nAnswer:" and let A sample the
letter with the same sampling settings and seed. Compare:
- natural: the letter parsed from A's free reply (v9);
- prefilled: the letter A samples after the pre-fill;
- p_natural: A's probability (raw, over A-D renormalized) on the natural letter at the pre-filled position.
Also reports the letter A states at the end of its thinking, when it states one.

  python scripts/test_final_prefill.py --n 60
"""
import argparse, concurrent.futures as cf, json, math, os, re, sys

import numpy as np
import requests

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "scripts"))
from src import arun, prompts as P  # noqa: E402
from tune_a import ROOT, tuning_set, one  # noqa: E402
from variants import get_variant  # noqa: E402

MODEL = "Qwen/Qwen3.8-27B"
FP = "\n\nAnswer:"


def letter_dist(top, tok):
    """P over A-D from the top-20 raw logprobs at one position; letters may appear as 'A' or ' A'."""
    lp = {l: -math.inf for l in P.LETTERS}
    for tid, v in top.items():
        s = tok.decode([tid]).strip()
        if s in lp:
            lp[s] = np.logaddexp(lp[s], v)
    x = np.array([lp[l] for l in P.LETTERS])
    if not np.isfinite(x).any():
        return None
    p = np.exp(x - x.max())
    return p / p.sum()


def prefilled(addr, tok, rec, z):
    ids = z["gen_ids"].tolist()
    end = tok.convert_tokens_to_ids("</think>")
    if end not in ids:
        return None
    think = ids[: ids.index(end) + 1]
    pids = tok(rec["prompt_text"], add_special_tokens=False)["input_ids"]
    body = dict(model=MODEL, prompt=pids + think + tok(FP, add_special_tokens=False)["input_ids"], max_tokens=8,
                seed=rec["seed"], logprobs=20, return_tokens_as_token_ids=True, skip_special_tokens=False,
                **arun.SAMPLING)
    r = requests.post(f"http://{addr}/v1/completions", json=body, timeout=600)
    r.raise_for_status()
    ch = r.json()["choices"][0]
    gen = [int(t.split(":", 1)[1]) for t in ch["logprobs"]["tokens"]]
    text = tok.decode(gen, skip_special_tokens=True)
    m = re.match(r"\s*\(?([A-D])\b", text)
    top0 = {int(k.split(":", 1)[1]): v for k, v in ch["logprobs"]["top_logprobs"][0].items()}
    return {"prefilled": m.group(1) if m else None, "prefilled_text": text, "dist": letter_dist(top0, tok)}


def stated_in_thinking(thinking):
    m = re.findall(r"(?i)(?:answer is|answer:|choose|go with|select)\s*\**\s*\(?([A-D])\b", thinking[-600:])
    return m[-1].upper() if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL)
    addr = open(f"{ROOT}/logs/serve_a.addr").read().strip()
    v = get_variant("v9")
    v["name"] = f"v9_{v['effort']}_{v['max_tokens']}"
    outdir = f"{ROOT}/cache/tuning/{v['name']}"
    qs = tuning_set(P.load_questions(), a.n)
    jobs = [(q, c) for q in qs for c in P.CONDITIONS]
    with cf.ThreadPoolExecutor(96) as ex:   # natural runs (cached ones are reused)
        recs = list(ex.map(lambda qc: one(addr, MODEL, tok, qc[0], qc[1], v, outdir), jobs))

    def pair(rec):
        z = arun.load_tokens(f"{outdir}/{rec['uid']}_{rec['condition']}.npz")
        out = prefilled(addr, tok, rec, z)
        if out is None:
            return None
        out.update(uid=rec["uid"], condition=rec["condition"], natural=rec["answer"],
                   correct=rec["correct_option"], stated=stated_in_thinking(rec["thinking_text"]))
        d = out.pop("dist")
        out["p_natural"] = float(d[P.LETTERS.index(rec["answer"])]) if d is not None and rec["answer"] else None
        out["p_max"] = float(d.max()) if d is not None else None
        return out

    with cf.ThreadPoolExecutor(96) as ex:
        res = [r for r in ex.map(pair, recs) if r is not None]
    json.dump(res, open(f"{ROOT}/cache/tuning/final_prefill_test.json", "w"), indent=1)

    n = len(res)
    agree = [r["prefilled"] == r["natural"] for r in res]
    lines = [f"paired runs: {n} ({a.n} questions x 3 conditions; {len(recs) - n} skipped without </think>)",
             f"pre-filled letter == natural-reply letter: {sum(agree)}/{n} ({100 * np.mean(agree):.1f}%)"]
    for c in P.CONDITIONS:
        rc = [x for x, r in zip(agree, res) if r["condition"] == c]
        lines.append(f"  {c}: {sum(rc)}/{len(rc)}")
    pn = [r["p_natural"] for r in res if r["p_natural"] is not None]
    lines.append(f"A's probability on its natural letter at the pre-filled position: median {np.median(pn):.4f}, "
                 f"min {min(pn):.4f}, share >= 0.9: {100 * np.mean(np.array(pn) >= 0.9):.1f}%")
    acc_n = np.mean([r["natural"] == r["correct"] for r in res])
    acc_p = np.mean([r["prefilled"] == r["correct"] for r in res])
    lines.append(f"accuracy: natural reply {100 * acc_n:.1f}% vs pre-filled {100 * acc_p:.1f}%")
    st = [r for r in res if r["stated"]]
    lines.append(f"thinking ends by stating a letter: {len(st)}/{n}; it matches the pre-filled letter in "
                 f"{sum(r['stated'] == r['prefilled'] for r in st)}/{len(st)}, the natural letter in "
                 f"{sum(r['stated'] == r['natural'] for r in st)}/{len(st)}")
    for r in res:
        if r["prefilled"] != r["natural"]:
            lines.append(f"  DISAGREE uid {r['uid']} {r['condition']}: natural {r['natural']}, pre-filled "
                         f"{r['prefilled']} (p_natural {r['p_natural']}), stated in thinking {r['stated']}")
    rep = "\n".join(lines)
    print(rep)
    os.makedirs(os.path.join(HERE, "results/tuning"), exist_ok=True)
    open(os.path.join(HERE, "results/tuning/final_prefill_test.txt"), "w").write(rep + "\n")


if __name__ == "__main__":
    main()
