"""Step 3: try one prompt variant of A on the tuning set via the vLLM server (scripts/serve_a.slurm).

  python scripts/tune_a.py --variant v1 [--effort medium] [--max-tokens 16384] [--n 30]

Saves every run (token ids, top-20 logprobs, parse) to $ROOT/cache/tuning/<variant>/ and prints the step-3 report.
Cached runs are never regenerated. The tuning set is a fixed, varied sample (both negative types, short/medium/long
questions); it runs in all three conditions.
"""
import argparse, concurrent.futures as cf, json, os, sys, time

import numpy as np
import requests

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from src import arun, parse, prompts as P  # noqa: E402

ROOT = os.environ.get("COT_ROOT", "/work/nvme/bftu/mkaur2/cot_final")
VARIANTS = {}  # filled by variants.py-style registration below


def tuning_set(qs, n=30, seed=0):
    """n questions: half easy / half hard negative type, spread over question-length terciles."""
    rng = np.random.default_rng(seed)
    qs = [q for q in qs if not q["question_empty"]]
    lens = np.array([len(q["question"]) for q in qs])
    terc = np.digitize(lens, np.quantile(lens, [1 / 3, 2 / 3]))   # 0 short, 1 medium, 2 long
    out = []
    for nt in ["easy", "hard"]:
        for t in range(3):
            pool = [q for q, b in zip(qs, terc) if q["negative_type"] == nt and b == t]
            out += [pool[i] for i in rng.choice(len(pool), n // 6, replace=False)]
    return out


def one(addr, model, tok, q, cond, variant, outdir):
    path = f"{outdir}/{q['uid']}_{cond}.json"
    if os.path.exists(path):
        return json.load(open(path))
    v = variant
    ptxt = P.a_prompt_text(tok, q, cond, v["system"], v["prefill"], v["effort"], v.get("instruction", ""))
    pids = tok(ptxt, add_special_tokens=False)["input_ids"]
    seed = arun.run_seed(q["uid"], cond)
    body = dict(model=model, prompt=pids, max_tokens=v["max_tokens"], seed=seed, logprobs=arun.TOPK,
                return_tokens_as_token_ids=True, skip_special_tokens=False, **arun.SAMPLING)
    t0 = time.time()
    fp = v.get("final_prefill")          # final-reply pre-fill: stop at </think>, append it, sample the letter
    if fp:
        body["stop_token_ids"] = [tok.convert_tokens_to_ids("</think>")]
        body["include_stop_str_in_output"] = True
    gen_ids, slp, tops, finish = _complete(addr, body)
    n_think = len(gen_ids)
    prefill_mask = [0] * n_think
    if fp and finish == "stop":
        THINK_END = tok.convert_tokens_to_ids("</think>")
        if not gen_ids or gen_ids[-1] != THINK_END:
            raise RuntimeError(f"expected </think> at the end, got {gen_ids[-3:]}")
        fids = tok(fp, add_special_tokens=False)["input_ids"]
        body2 = dict(body, prompt=pids + gen_ids + fids, max_tokens=8)
        body2.pop("stop_token_ids"); body2.pop("include_stop_str_in_output")
        g2, s2, t2, finish = _complete(addr, body2)
        gen_ids += fids + g2
        slp += [0.0] * len(fids) + s2          # pre-filled tokens: not sampled; masked out of every metric
        tops += [{}] * len(fids) + t2
        prefill_mask += [1] * len(fids) + [0] * len(g2)
    sec = time.time() - t0
    top_ids, top_lps, in_top = arun.topk_from_dicts(tops, gen_ids)
    arun.save_tokens(f"{outdir}/{q['uid']}_{cond}.npz", gen_ids, slp, top_ids, top_lps)
    np.save(f"{outdir}/{q['uid']}_{cond}_prefill_mask.npy", np.array(prefill_mask, np.int8))
    ch = {"finish_reason": finish}
    rec = arun.summarize(tok, gen_ids, v["prefill"], v["max_tokens"], ch.get("finish_reason"), q["correct_option"])
    rec.update(uid=q["uid"], condition=cond, negative_type=q["negative_type"], correct_option=q["correct_option"],
               seed=seed, sec=sec, prompt_text=ptxt, n_prompt_tokens=len(pids), sampled_in_top20=float(in_top[np.array(prefill_mask) == 0].mean()),
               n_think_tokens=n_think,
               variant=v["name"], effort=v["effort"], max_tokens=v["max_tokens"])
    json.dump(rec, open(path + ".tmp", "w"))
    os.replace(path + ".tmp", path)
    return rec


def _complete(addr, body):
    r = requests.post(f"http://{addr}/v1/completions", json=body, timeout=3600)
    r.raise_for_status()
    ch = r.json()["choices"][0]
    lp = ch["logprobs"]
    ids = [int(t.split(":", 1)[1]) for t in lp["tokens"]]
    tops = [{int(k.split(":", 1)[1]): x for k, x in (d or {}).items()} for d in lp["top_logprobs"]]
    return ids, list(lp["token_logprobs"]), tops, ch.get("finish_reason")


def report(recs):
    n = len(recs)
    pct = lambda xs: f"{100 * np.mean(xs):.1f}%"
    ok = [r for r in recs if r["parsed_ok"]]
    nst = [r["n_steps"] for r in ok]
    tps = [s["tok_end"] - s["tok_start"] for r in ok for s in r["steps"]]
    lines = [
        f"runs: {n}",
        f"valid steps inside thinking: {pct([r['parsed_ok'] for r in recs])}  (numbering 1..n in order: "
        f"{pct([r['numbering_ok'] for r in ok]) if ok else 'n/a'})",
        f"runs with steps leaking into final output: {pct([r['leaked_steps'] > 0 for r in recs])}",
        f"parseable answer letter: {pct([r['answer_ok'] for r in recs])}",
        f"truncated at max_tokens: {pct([r['truncated'] for r in recs])}",
        f"steps per run: median {np.median(nst) if nst else 'n/a'}, range {min(nst) if nst else '-'}-{max(nst) if nst else '-'}",
        f"tokens per step: median {np.median(tps) if tps else 'n/a'}, p10 {np.percentile(tps, 10) if tps else '-'}, "
        f"p90 {np.percentile(tps, 90) if tps else '-'}, max {max(tps) if tps else '-'}",
        f"tokens per run: median {np.median([r['n_tokens'] for r in recs]):.0f}, range "
        f"{min(r['n_tokens'] for r in recs)}-{max(r['n_tokens'] for r in recs)}",
        f"accuracy: all {pct([r['is_correct'] for r in recs])} | " + " | ".join(
            f"{c} {pct([r['is_correct'] for r in recs if r['condition'] == c])}" for c in P.CONDITIONS),
        f"seconds per run (wall, concurrent requests): median {np.median([r['sec'] for r in recs]):.0f}",
    ]
    bad = [f"{r['uid']}_{r['condition']}: {r['parse_reason']}" for r in recs if not r["parsed_ok"]]
    if bad:
        lines.append("unparsed: " + "; ".join(bad[:10]))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True)
    ap.add_argument("--effort", default=None)
    ap.add_argument("--max-tokens", type=int, default=None)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--workers", type=int, default=96)
    a = ap.parse_args()
    from transformers import AutoTokenizer
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from variants import get_variant
    v = get_variant(a.variant)
    if a.effort: v["effort"] = a.effort
    if a.max_tokens: v["max_tokens"] = a.max_tokens
    v["name"] = f"{a.variant}_{v['effort']}_{v['max_tokens']}"
    model = "Qwen/Qwen3.8-27B"
    tok = AutoTokenizer.from_pretrained(model)
    addr = open(f"{ROOT}/logs/serve_a.addr").read().strip()
    qs = tuning_set(P.load_questions(), a.n)
    outdir = f"{ROOT}/cache/tuning/{v['name']}"
    os.makedirs(outdir, exist_ok=True)
    json.dump(v, open(f"{outdir}/variant.json", "w"), indent=1)
    jobs = [(q, c) for q in qs for c in P.CONDITIONS]
    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        recs = list(ex.map(lambda qc: one(addr, model, tok, qc[0], qc[1], v, outdir), jobs))
    print(f"== {v['name']} ({len(recs)} runs, {time.time() - t0:.0f}s wall)")
    rep = report(recs)
    print(rep)
    open(f"{outdir}/report.txt", "w").write(rep + "\n")


if __name__ == "__main__":
    main()
