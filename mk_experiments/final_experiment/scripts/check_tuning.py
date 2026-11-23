"""Self-checks on a tuning variant's cached runs (CLAUDE.md section 9, the parts that apply in step 3).
  python scripts/check_tuning.py v9fp_medium_16384
- every step span's decoded token ids reproduce the step text (apart from cleanup whitespace / markdown);
- re-parsing the stored token ids gives the stored parse;
- DeepConf token confidence from the stored top-20 is >= log 20 everywhere (pre-filled tokens excluded);
- how often the sampled token is outside the top-20;
- outliers (most steps, longest step)."""
import glob, json, math, os, sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
from src import arun, parse  # noqa: E402

ROOT = os.environ.get("COT_ROOT", "/work/nvme/bftu/mkaur2/cot_final")


def main(name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.8-27B")
    d = f"{ROOT}/cache/tuning/{name}"
    v = json.load(open(f"{d}/variant.json"))
    recs = [json.load(open(f)) for f in sorted(glob.glob(f"{d}/*_*.json"))]
    n_span_bad = n_steps = n_reparse_bad = 0
    min_conf, out_top, n_tok = np.inf, 0, 0
    for r in recs:
        z = arun.load_tokens(f"{d}/{r['uid']}_{r['condition']}.npz")
        mpath = f"{d}/{r['uid']}_{r['condition']}_prefill_mask.npy"
        mask = np.load(mpath).astype(bool) if os.path.exists(mpath) else np.zeros(len(z["gen_ids"]), bool)
        ids = z["gen_ids"].tolist()
        pr = parse.parse_run(parse.token_bytes(tok, ids), prefill_text=v["prefill"])
        if [s.__dict__ for s in pr.steps] != r["steps"] or pr.answer != r["answer"]:
            n_reparse_bad += 1
        for s in pr.steps:
            n_steps += 1
            dec = tok.decode(ids[s.tok_start:s.tok_end], skip_special_tokens=False).strip(parse._STRAY)
            if dec != s.text:
                n_span_bad += 1
                if n_span_bad <= 3:
                    print("SPAN MISMATCH", r["uid"], r["condition"], s.idx, repr(dec[:80]), repr(s.text[:80]))
        lps = z["top_lps"][~mask]
        conf = -lps.mean(1)
        min_conf = min(min_conf, conf.min())
        out_top += int((~np.any(z["top_ids"][~mask] == z["gen_ids"][~mask][:, None], 1)).sum())
        n_tok += int((~mask).sum())
    print(f"runs {len(recs)} | steps {n_steps} | span mismatches {n_span_bad} | re-parse mismatches {n_reparse_bad}")
    print(f"DeepConf token confidence min {min_conf:.4f} vs log 20 = {math.log(20):.4f} -> "
          f"{'OK' if min_conf >= math.log(20) - 1e-4 else 'VIOLATION'}")
    print(f"sampled token outside top-20: {out_top} of {n_tok} tokens ({100 * out_top / max(n_tok, 1):.3f}%)")
    big = sorted(recs, key=lambda r: -r["n_steps"])[:2]
    for r in big:
        print(f"most steps: {r['uid']}_{r['condition']} n_steps={r['n_steps']} n_tokens={r['n_tokens']}")
    ls = max(((s["tok_end"] - s["tok_start"], r["uid"], r["condition"], s["idx"]) for r in recs for s in r["steps"]))
    print("longest step (tokens, uid, cond, idx):", ls)


if __name__ == "__main__":
    main(sys.argv[1])
