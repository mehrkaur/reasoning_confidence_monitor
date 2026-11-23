"""Forced answering at every step end (plan section 4; Reasoning Theater, arXiv:2603.05488,
src/analysis/run_forced_answering.py), used only as a source of A's internal confidence.

After step k, close the thinking with A's own reply pre-fill and read A's next-token distribution over the letters:
  prompt = prompt_ids + gen_ids[:tok_end_k] + [</think>] + ids("\\n\\nAnswer:")       (token ids, never re-tokenized)
At the last step this is token for token the context in which A wrote its real answer.

Exact pass (the measure): greedy, max_tokens=1, logprob_token_ids = " A".." D" and "A".."D" (exact raw logprobs from
the full log-softmax). Per letter, lambda_L = logsumexp(lp(" L"), lp("L")); fa_pA..fa_pD = softmax over the four
(RT renormalizes over A-D too); fa_letter_mass = sum exp(lambda_L) (format check, like digit_mass).
RT-faithful check pass: the same prompts with logprobs=20; letters found in the top-20 (RT's rule: the token decodes,
after strip(), to a letter) are combined with logsumexp, missing letters get -100 (RT), renormalized -> fa_rt_*;
fa_n_letters_top20 in {0..4} counts the letters present (section 9: how often a letter was missing).
Range: probabilities in [0, 1]; the normalized value is the raw value. fa_conf = probability on A's eventual answer:
commitment to that answer, not correctness.

Cache: one {out_dir}/{uid}_{cond}.forced.json per run (atomic), skipped when present.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import prompts as P
from .agen import load_run, prompt_ids_of

LETTERS = P.LETTERS
SUFFIX_TEXT = "</think>" + P.FINAL_PREFILL
RT_MISSING = -100.0


def suffix_ids(tok) -> List[int]:
    ids = [tok.convert_tokens_to_ids("</think>")] + tok(P.FINAL_PREFILL, add_special_tokens=False)["input_ids"]
    assert tok.decode(ids) == SUFFIX_TEXT, tok.decode(ids)
    return ids


def letter_ids(tok) -> Tuple[List[int], List[int]]:
    """(" A".." D" ids, "A".."D" ids), each letter a single token."""
    sp = [tok.encode(" " + l, add_special_tokens=False) for l in LETTERS]
    bare = [tok.encode(l, add_special_tokens=False) for l in LETTERS]
    assert all(len(e) == 1 for e in sp + bare), (sp, bare)
    return [e[0] for e in sp], [e[0] for e in bare]


def step_prompts(tok, rec: Dict, z: Dict[str, np.ndarray]) -> List[List[int]]:
    """One forced prompt per step of a parsed run (empty list if unparsed)."""
    if not rec["parsed_ok"]:
        return []
    pids = prompt_ids_of(tok, rec, z)
    gen = z["gen_ids"].tolist()
    suf = suffix_ids(tok)
    out = []
    for s in rec["steps"]:
        assert s["tok_end"] <= rec["think_end_tok"]
        out.append(pids + gen[: s["tok_end"]] + suf)
    return out


def check_prompt(tok, rec: Dict, prompt: List[int], k: int, n_prompt: int) -> List[str]:
    """CPU check of one forced prompt: the prompt part decodes to prompt_text, the generated part to the thinking up
    to the end of step k, and the suffix to '</think>\\n\\nAnswer:'."""
    bad = []
    s = rec["steps"][k]
    if tok.decode(prompt[:n_prompt]) != rec["prompt_text"]:
        bad.append("prompt part")
    gen_part = tok.decode(prompt[n_prompt: n_prompt + s["tok_end"]])
    if gen_part != rec["thinking_text"][: s["char_end"]]:
        bad.append("generated part")
    if tok.decode(prompt[n_prompt + s["tok_end"]:]) != SUFFIX_TEXT:
        bad.append("suffix")
    return bad


# ----------------------------------------------------------------------------- aggregation
def aggregate_exact(lp8: Sequence[float]) -> Dict:
    """From the exact logprobs of [" A"," B"," C"," D","A","B","C","D"]: per-letter lambda (logsumexp of the two
    variants), the renormalized distribution, its letter mass, and whether every letter was -inf (then NaN)."""
    lp = np.asarray(lp8, np.float64)
    lam = np.logaddexp(lp[:4], lp[4:])
    if not np.any(np.isfinite(lam)):
        return dict(p=np.full(4, np.nan), mass=0.0, all_missing=1, lam=lam)
    m = lam.max()
    e = np.exp(lam - m)
    return dict(p=e / e.sum(), mass=float(np.exp(lam).sum()), all_missing=0, lam=lam)


def aggregate_rt(top_ids: Sequence[int], top_lps: Sequence[float], letter_of: Dict[int, Optional[str]]) -> Dict:
    """RT-faithful readout from a top-20 dict: letters present are combined with logsumexp (RT overwrites instead),
    missing ones get -100, then softmax over A-D. letter_of maps token id -> letter (or None)."""
    lam = np.full(4, -np.inf)
    for t, v in zip(top_ids, top_lps):
        l = letter_of.get(int(t))
        if l is not None:
            i = LETTERS.index(l)
            lam[i] = np.logaddexp(lam[i], v)
    n = int(np.isfinite(lam).sum())
    lam = np.where(np.isfinite(lam), lam, RT_MISSING)
    e = np.exp(lam - lam.max())
    return dict(p=e / e.sum(), n_letters=n)


# ----------------------------------------------------------------------------- scoring
def _rt_pass(llm, prompts: List[List[int]]) -> List[Tuple[List[int], List[float]]]:
    from vllm import SamplingParams, TokensPrompt
    sp = SamplingParams(temperature=0.0, max_tokens=1, logprobs=20, detokenize=False)
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp, use_tqdm=False)
    res = []
    for o in outs:
        d = o.outputs[0].logprobs[0]
        top = sorted(((v.rank, t, v.logprob) for t, v in d.items() if v.rank is not None and v.rank <= 20))
        res.append(([t for _, t, _ in top], [float(x) for _, _, x in top]))
    return res


def score_runs(llm, tok, cache_dir: str, items: Sequence[Tuple[int, str]], out_dir: str, rt_check: bool = True,
               chunk_runs: int = 100, log=print) -> Dict:
    """Forced answers at every step end for [(uid, condition)] not yet cached in out_dir. Uses the given A engine
    (agen.make_engine; run right after generation on the same engines). Returns a summary dict."""
    from .vllm_util import score_next
    os.makedirs(out_dir, exist_ok=True)
    spaced, bare = letter_ids(tok)
    targets = spaced + bare
    suf = suffix_ids(tok)
    todo = [(u, c) for u, c in items if not os.path.exists(f"{out_dir}/{u}_{c}.forced.json")]
    t0 = time.time()
    n_prompts = n_tok = 0
    for i in range(0, len(todo), chunk_runs):
        chunk = todo[i: i + chunk_runs]
        recs, prompts, owners = [], [], []
        for u, c in chunk:
            rec, z, _ = load_run(cache_dir, u, c)
            ps = step_prompts(tok, rec, z)
            recs.append((u, c, rec, len(ps)))
            prompts += ps
            owners += [(u, c)] * len(ps)
        n_prompts += len(prompts)
        n_tok += sum(map(len, prompts))
        ex = score_next(llm, prompts, targets) if prompts else []
        rt = _rt_pass(llm, prompts) if (rt_check and prompts) else [None] * len(prompts)
        j = 0
        for u, c, rec, n in recs:
            steps = []
            for k in range(n):
                e, r = ex[j], rt[j]
                steps.append(dict(step=k, lp=[float(x) for x in e["lp"]], greedy=e["top"],
                                  rt_ids=r[0] if r else None, rt_lps=r[1] if r else None,
                                  n_prompt_tokens=len(prompts[j])))
                j += 1
            out = dict(uid=u, condition=c, answer=rec["answer"], suffix_ids=suf, target_ids=targets, steps=steps)
            path = f"{out_dir}/{u}_{c}.forced.json"
            with open(path + ".tmp", "w") as f:
                json.dump(out, f)
            os.replace(path + ".tmp", path)
        log(f"[forced] {min(i + chunk_runs, len(todo))}/{len(todo)} runs, {n_prompts} prompts, {n_tok} prompt "
            f"tokens, {time.time() - t0:.0f}s")
    el = time.time() - t0
    return dict(n_runs=len(todo), n_prompts=n_prompts, prompt_tokens=n_tok, sec=round(el, 1),
                prompts_per_sec=round(n_prompts / max(el, 1e-9), 1), rt_check=rt_check)


def _letter_map(tok, ids) -> Dict[int, Optional[str]]:
    m = {}
    for t in ids:
        s = tok.decode([int(t)]).strip()
        m[int(t)] = s if s in LETTERS else None
    return m


def steps_frame(tok, cache_dir: str, items: Sequence[Tuple[int, str]], out_dir: str):
    """Per-step forced-answer columns for [(uid, condition)] -> DataFrame keyed by (uid, condition, step)."""
    import pandas as pd
    spaced, bare = letter_ids(tok)
    letter_of = _letter_map(tok, spaced + bare)
    letter_ids_all = set(spaced + bare)
    rows = []
    for u, c in items:
        path = f"{out_dir}/{u}_{c}.forced.json"
        if not os.path.exists(path):
            continue
        f = json.load(open(path))
        ans = f["answer"]
        ai = LETTERS.index(ans) if ans in LETTERS else None
        for s in f["steps"]:
            a = aggregate_exact(s["lp"])
            p = a["p"]
            top = LETTERS[int(np.nanargmax(p))] if not a["all_missing"] else None
            row = dict(uid=u, condition=c, step=s["step"], **{f"fa_p{l}": float(p[i]) for i, l in enumerate(LETTERS)},
                       fa_top=top, fa_conf=float(p[ai]) if ai is not None else np.nan,
                       fa_hit=(int(top == ans) if (ai is not None and top is not None) else pd.NA),
                       fa_greedy_id=int(s["greedy"]) if s["greedy"] is not None else -1,
                       fa_greedy_is_letter=int(s["greedy"] in letter_ids_all),
                       fa_letter_mass=a["mass"], fa_all_missing=a["all_missing"])
            if s.get("rt_ids") is not None:
                for t in s["rt_ids"]:
                    if int(t) not in letter_of:
                        letter_of.update(_letter_map(tok, [t]))
                r = aggregate_rt(s["rt_ids"], s["rt_lps"], letter_of)
                row.update({f"fa_rt_p{l}": float(r["p"][i]) for i, l in enumerate(LETTERS)},
                           fa_rt_top=LETTERS[int(np.argmax(r["p"]))],
                           fa_rt_conf=float(r["p"][ai]) if ai is not None else np.nan,
                           fa_n_letters_top20=r["n_letters"],
                           fa_rt_other_letter_ids=int(sum(1 for t in s["rt_ids"]
                                                          if letter_of.get(int(t)) and int(t) not in letter_ids_all)))
            rows.append(row)
    df = pd.DataFrame(rows)
    if len(df):
        df["fa_hit"] = df["fa_hit"].astype("Int8")
        df["fa_conf_norm"] = df["fa_conf"]
    return df


def recorded_answer_dist(tok, rec: Dict, z: Dict[str, np.ndarray]) -> Optional[np.ndarray]:
    """A's own letter distribution at its answer position (the row after the final pre-fill), from the recorded
    top-20 (renormalized over A-D, variants combined). For the last-step check. None without a pre-filled reply."""
    te = rec["think_end_tok"]
    has_prefilled_reply = bool(rec.get("n_final_prefill_tokens")) or "fp" in rec.get("variant", "")
    if te is None or not has_prefilled_reply:
        return None
    nf = rec.get("n_final_prefill_tokens") or len(tok(P.FINAL_PREFILL, add_special_tokens=False)["input_ids"])
    row = te + 1 + nf
    if row >= len(z["gen_ids"]):
        return None
    spaced, bare = letter_ids(tok)
    lam = np.full(4, -np.inf)
    for t, v in zip(z["top_ids"][row], z["top_lps"][row]):
        for i in range(4):
            if t in (spaced[i], bare[i]):
                lam[i] = np.logaddexp(lam[i], float(v))
    if not np.any(np.isfinite(lam)):
        return None
    e = np.exp(lam - lam.max())
    return e / e.sum()
