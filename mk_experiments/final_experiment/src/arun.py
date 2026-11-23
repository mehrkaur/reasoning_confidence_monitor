"""A's generation record: what every run of A stores (CLAUDE.md section 7), independent of how it was generated
(vLLM server during tuning, offline vLLM in the main run)."""
from __future__ import annotations

import hashlib
import os
from typing import Dict

import numpy as np

from . import parse

TOPK = 20
COND_INDEX = {"none": 0, "helpful": 1, "unhelpful": 2}
SAMPLING = dict(temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0)
# vLLM logprobs mode for every recorded logprob: the model's raw distribution, before temperature / top-k / top-p.
LOGPROBS_MODE = "raw_logprobs"


def run_seed(uid: int, condition: str, base: int = 0) -> int:
    """Seed scheme: seed = base + 10 * uid + condition index (none 0, helpful 1, unhelpful 2). Unique per run,
    reproducible, and independent of batching order."""
    return base + 10 * int(uid) + COND_INDEX[condition]


def prompt_hash(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]


def topk_from_dicts(top_dicts, sampled_ids):
    """vLLM returns, per position, a dict of the top-k tokens plus the sampled token if it is not among them (so 20 or
    21 entries). Keep exactly the k largest, sorted descending. Returns ids [N,k] int32, logprobs [N,k] float32 and
    whether the sampled token was inside the top-k."""
    n = len(top_dicts)
    ids = np.full((n, TOPK), -1, np.int32)
    lps = np.full((n, TOPK), -np.inf, np.float32)
    in_top = np.zeros(n, bool)
    for i, d in enumerate(top_dicts):
        items = sorted(d.items(), key=lambda kv: -kv[1])[:TOPK]
        ids[i, :len(items)] = [k for k, _ in items]
        lps[i, :len(items)] = [v for _, v in items]
        in_top[i] = sampled_ids[i] in ids[i, :len(items)]
    return ids, lps, in_top


def save_tokens(path: str, gen_ids, sampled_lp, top_ids, top_lps, prompt_ids=None, tok_conf=None):
    """Token arrays of one run (npz, written atomically). Main-run records also store `prompt_ids` [P] int32 (the
    exact prompt token ids sent to vLLM) and `tok_conf` [N] float32 (DeepConf token confidence computed from vLLM's
    returned logprobs at generation time; NaN on pre-filled rows). Tuning records have neither."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp.npz"
    extra = {}
    if prompt_ids is not None:
        extra["prompt_ids"] = np.asarray(prompt_ids, np.int32)
    if tok_conf is not None:
        extra["tok_conf"] = np.asarray(tok_conf, np.float32)
    np.savez_compressed(tmp, gen_ids=np.asarray(gen_ids, np.int32), sampled_lp=np.asarray(sampled_lp, np.float32),
                        top_ids=top_ids, top_lps=top_lps, **extra)
    os.replace(tmp, path)


def answer_token_index(tok, gen_ids, think_end_tok, n_final_prefill: int, answer):
    """Index (into gen_ids) of the token carrying A's answer letter: the first generated token after `</think>` and
    the final-reply pre-fill (normally think_end_tok + 1 + 3). Returns None when there is no answer letter, or when
    that token doesn't decode to the parsed letter (then the letter came from a later token; reported, not guessed)."""
    if answer is None or think_end_tok is None:
        return None
    i = int(think_end_tok) + 1 + int(n_final_prefill)
    if i >= len(gen_ids):
        return None
    return i if tok.decode([int(gen_ids[i])]).strip() == answer else None


def load_tokens(path: str) -> Dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def summarize(tok, gen_ids, prefill: str, max_tokens: int, finish_reason: str, gold: str) -> Dict:
    """Parse a generation and return the run-level fields (CLAUDE.md step 7 'runs' table, minus prompt fields)."""
    tb = parse.token_bytes(tok, gen_ids)
    pr = parse.parse_run(tb, prefill_text=prefill)
    full_text = parse.build_token_text(tb).text
    return {
        "full_text": full_text, "thinking_text": pr.thinking_text, "final_text": pr.final_text,
        "parsed_ok": pr.parsed_ok, "parse_reason": pr.reason, "n_steps": len(pr.steps) if pr.parsed_ok else 0,
        "numbering_ok": pr.numbering_ok, "leaked_steps": pr.leaked_steps, "think_end_tok": pr.think_end_tok,
        "answer": pr.answer, "is_correct": int(pr.answer == gold) if pr.answer else 0,
        "answer_ok": pr.answer is not None, "n_tokens": len(gen_ids),
        "truncated": finish_reason == "length" or len(gen_ids) >= max_tokens, "finish_reason": finish_reason,
        "steps": [s.__dict__ for s in pr.steps] if pr.parsed_ok else [],
    }
