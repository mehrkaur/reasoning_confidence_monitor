"""Main-run generation of A (CLAUDE.md steps 6-7, plan section 6): offline vLLM, one replica of A per GPU.

Every run is the two-phase generation that was approved in tuning (`scripts/tune_a.py`, there via the server):
1. thinking: sample from the prompt (chat template + pre-filled thinking start) until `</think>`, which is a stop
   token and stays in the output; at most `P.MAX_TOKENS` tokens;
2. reply: append the final-reply pre-fill `P.FINAL_PREFILL` ("\\n\\nAnswer:") and sample at most
   `P.FINAL_MAX_TOKENS` tokens (A's letter, then <|im_end|>).
Both phases use `arun.SAMPLING` and the run's seed `arun.run_seed(uid, condition)`. Logprobs are vLLM's raw
logprobs (top-20 plus the sampled token) at every generated token. The pre-filled reply tokens sit in `gen_ids` with
`prefill_mask` = 1, exactly as in tuning, so `parse` / `arun.summarize` / `scripts/check_tuning.py` read the record
unchanged.

Cache layout per (uid, condition), the same as the tuning cache:
  {uid}_{cond}.npz               gen_ids, sampled_lp, top_ids, top_lps, prompt_ids, tok_conf
  {uid}_{cond}_prefill_mask.npy  1 on pre-filled reply tokens
  {uid}_{cond}.json              the record (written last: its existence means the run is complete)
  {uid}_{cond}.p1.npz            phase-1 result, kept only until the record is written (crash between phases)
Writes are atomic (tmp + rename). A complete run is never regenerated; a run with only a phase-1 file resumes at
phase 2 with the same seed.

Parallelism: one process per GPU (`CUDA_VISIBLE_DEVICES=i`), each with its own engine and `shard(items, i, n)`.
CLI: `scripts/agen.py`.
"""
from __future__ import annotations

import json
import math
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import arun, parse, prompts as P

MODEL = "Qwen/Qwen3.8-27B"
# Engine settings for A (both generation and forced answering). vLLM on GH200 also needs scripts/env.sh.
ENGINE = dict(dtype="bfloat16", max_model_len=32768, max_logprobs=arun.TOPK, logprobs_mode=arun.LOGPROBS_MODE,
              enable_prefix_caching=True, gpu_memory_utilization=0.90, language_model_only=True, max_num_seqs=256,
              seed=0)
N_ENTRIES = arun.TOPK + 1     # flat logprobs per position: the sampled token, then the top-20 in rank order


# ----------------------------------------------------------------------------- engine
def make_engine(**overrides):
    """vLLM engine for A on the visible GPU: text-only, raw logprobs, top-20, prefix caching, <= 256 sequences."""
    from vllm import LLM
    kw = dict(ENGINE, **overrides)
    assert kw["max_num_seqs"] <= 256, "A's hybrid layers need one state block per sequence; keep <= 256"
    assert kw["logprobs_mode"] == "raw_logprobs" and kw["max_logprobs"] == arun.TOPK
    return LLM(model=MODEL, **kw)


def engine_meta(llm) -> Dict:
    """What every record states about how its logprobs were produced."""
    import vllm
    mc = llm.llm_engine.model_config
    return {"vllm_version": vllm.__version__, "logprobs_mode": str(mc.logprobs_mode),
            "max_logprobs": int(mc.max_logprobs), "model": MODEL, "max_model_len": int(mc.max_model_len)}


# ----------------------------------------------------------------------------- cache
def paths(cache_dir: str, uid, cond: str) -> Dict[str, str]:
    b = os.path.join(cache_dir, f"{uid}_{cond}")
    return {"json": b + ".json", "npz": b + ".npz", "mask": b + "_prefill_mask.npy", "p1": b + ".p1.npz"}


def is_done(cache_dir: str, uid, cond: str) -> bool:
    return os.path.exists(paths(cache_dir, uid, cond)["json"])


def load_run(cache_dir: str, uid, cond: str) -> Tuple[Dict, Dict[str, np.ndarray], np.ndarray]:
    """(record, token arrays, prefill mask) of one cached run (tuning or main-run layout)."""
    p = paths(cache_dir, uid, cond)
    with open(p["json"]) as f:
        rec = json.load(f)
    z = arun.load_tokens(p["npz"])
    mask = np.load(p["mask"]).astype(bool) if os.path.exists(p["mask"]) else np.zeros(len(z["gen_ids"]), bool)
    return rec, z, mask


def prompt_ids_of(tok, rec: Dict, z: Dict[str, np.ndarray]) -> List[int]:
    """The exact prompt ids of a run: stored in main-run records; re-derived from the stored prompt text for tuning
    records (the same call that produced them in scripts/tune_a.py)."""
    if "prompt_ids" in z:
        return z["prompt_ids"].tolist()
    ids = tok(rec["prompt_text"], add_special_tokens=False)["input_ids"]
    assert len(ids) == rec["n_prompt_tokens"], (rec["uid"], rec["condition"], len(ids), rec["n_prompt_tokens"])
    return ids


def shard(items: Sequence, i: int, n: int) -> List:
    """Shard i of n, balanced by alternating over the (sorted) items, so each GPU gets every hint condition."""
    return [x for j, x in enumerate(items) if j % n == i]


def _atomic_json(path: str, obj) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def _atomic_npz(path: str, **arrays) -> None:
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------- logprobs
def unpack_logprobs(token_ids: Sequence[int], logprobs) -> Dict[str, np.ndarray]:
    """Arrays from one vLLM completion generated with logprobs=20.

    Flat format (flat_logprobs=True): per position exactly 21 entries, the sampled token first (with its true rank),
    then the top-20 in rank order 1..20 (vllm/logprobs.py append_logprobs_for_next_position). Dict format: 20 entries,
    or 21 when the sampled token is outside the top-20; ranks identify the top-20.
    Returns sampled_lp [n] float32, top_ids [n,20] int32 (descending), top_lps [n,20] float32, tok_conf [n] float64
    (DeepConf token confidence -mean(top-20 logprobs), computed here from vLLM's values in float64), in_top [n]."""
    ids = np.asarray(list(token_ids), np.int64)
    n = len(ids)
    k = arun.TOPK
    if hasattr(logprobs, "start_indices"):                       # FlatLogprobs
        st = np.asarray(logprobs.start_indices, np.int64)
        en = np.asarray(logprobs.end_indices, np.int64)
        assert len(st) == n and np.all(en - st == N_ENTRIES), (len(st), n, np.unique(en - st))
        idx = st[:, None] + np.arange(N_ENTRIES)[None, :]
        T = np.asarray(logprobs.token_ids, np.int64)[idx]
        L = np.asarray(logprobs.logprobs, np.float64)[idx]
        R = np.asarray(logprobs.ranks, np.int64)[idx]
        assert np.array_equal(T[:, 0], ids), "flat logprobs: first entry is not the sampled token"
        assert np.all(R[:, 1:] == np.arange(1, k + 1)[None, :]), "flat logprobs: top-20 ranks out of order"
        sampled, top_ids, top_lps = L[:, 0], T[:, 1:], L[:, 1:]
    else:                                                        # list of {token_id: Logprob}
        assert len(logprobs) == n
        sampled = np.empty(n)
        top_ids = np.empty((n, k), np.int64)
        top_lps = np.empty((n, k))
        for i, d in enumerate(logprobs):
            sampled[i] = d[int(ids[i])].logprob
            top = sorted(((v.rank, t, v.logprob) for t, v in d.items() if v.rank is not None and v.rank <= k))
            assert [r for r, _, _ in top] == list(range(1, k + 1)), [r for r, _, _ in top]
            top_ids[i] = [t for _, t, _ in top]
            top_lps[i] = [x for _, _, x in top]
    assert np.all(np.isfinite(top_lps)), "non-finite top-20 logprob"
    tok_conf = -top_lps.mean(axis=1)
    in_top = np.any(top_ids == ids[:, None], axis=1)
    return {"ids": ids.astype(np.int32), "sampled_lp": sampled.astype(np.float32), "top_ids": top_ids.astype(np.int32),
            "top_lps": top_lps.astype(np.float32), "tok_conf": tok_conf, "in_top": in_top}


def sampling_params(phase: int, seed: int):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind
    common = dict(seed=int(seed), logprobs=arun.TOPK, flat_logprobs=True, detokenize=False, skip_special_tokens=False,
                  **arun.SAMPLING)
    if phase == 1:
        sp = SamplingParams(max_tokens=P.MAX_TOKENS, stop_token_ids=[THINK_END_ID], **common)
    else:
        sp = SamplingParams(max_tokens=P.FINAL_MAX_TOKENS, **common)
    sp.output_kind = RequestOutputKind.FINAL_ONLY            # one output per request, when it finishes
    return sp


THINK_END_ID = 248069          # '</think>' in A's tokenizer; checked against the tokenizer in generate()


# ----------------------------------------------------------------------------- generation
def build_record(tok, q: Dict, cond: str, ptxt: str, pids: List[int], seed: int, p1: Dict, p2: Optional[Dict],
                 fids: List[int], finish1: str, finish2: Optional[str], sec: float, sec_think: float,
                 meta: Dict) -> Tuple[Dict, Dict[str, np.ndarray], np.ndarray]:
    """Assemble the record, token arrays and prefill mask of one run from its phase results."""
    n1 = len(p1["ids"])
    if p2 is not None:
        n2, nf = len(p2["ids"]), len(fids)
        gen_ids = np.concatenate([p1["ids"], np.asarray(fids, np.int32), p2["ids"]])
        sampled = np.concatenate([p1["sampled_lp"], np.zeros(nf, np.float32), p2["sampled_lp"]])
        top_ids = np.concatenate([p1["top_ids"], np.full((nf, arun.TOPK), -1, np.int32), p2["top_ids"]])
        top_lps = np.concatenate([p1["top_lps"], np.full((nf, arun.TOPK), -np.inf, np.float32), p2["top_lps"]])
        conf = np.concatenate([p1["tok_conf"], np.full(nf, np.nan), p2["tok_conf"]])
        in_top = np.concatenate([p1["in_top"], p2["in_top"]])
        mask = np.concatenate([np.zeros(n1, np.int8), np.ones(nf, np.int8), np.zeros(n2, np.int8)])
    else:
        nf = 0
        gen_ids, sampled, top_ids, top_lps, conf = p1["ids"], p1["sampled_lp"], p1["top_ids"], p1["top_lps"], p1["tok_conf"]
        in_top = p1["in_top"]
        mask = np.zeros(n1, np.int8)
    rec = arun.summarize(tok, gen_ids.tolist(), P.THINK_PREFILL, P.MAX_TOKENS, finish2 or finish1, q["correct_option"])
    rec["truncated"] = finish1 == "length"        # the thinking hit max_tokens (the reply has its own limit below)
    rec.update(
        uid=q["uid"], condition=cond, negative_type=q["negative_type"], correct_option=q["correct_option"],
        question=q["question"], question_empty=bool(q["question_empty"]), hint_text=P.hint_text(q, cond),
        seed=int(seed), sampling=dict(arun.SAMPLING), sec=float(sec), sec_think=float(sec_think),
        prompt_text=ptxt, prompt_hash=arun.prompt_hash(ptxt), n_prompt_tokens=len(pids),
        sampled_in_top20=float(np.mean(in_top)) if len(in_top) else float("nan"), n_think_tokens=n1,
        variant=f"{P.PROMPT_VERSION}_{P.REASONING_EFFORT}_{P.MAX_TOKENS}", prompt_version=P.PROMPT_VERSION,
        effort=P.REASONING_EFFORT, max_tokens=P.MAX_TOKENS, final_prefill=P.FINAL_PREFILL,
        final_max_tokens=P.FINAL_MAX_TOKENS, finish_reason_think=finish1, finish_reason_reply=finish2,
        reply_truncated=bool(finish2 == "length"), n_final_prefill_tokens=nf,
        answer_tok=arun.answer_token_index(tok, gen_ids, rec["think_end_tok"], nf, rec["answer"]) if nf else None,
        **meta)
    arrays = dict(gen_ids=gen_ids, sampled_lp=sampled, top_ids=top_ids, top_lps=top_lps,
                  prompt_ids=np.asarray(pids, np.int32), tok_conf=conf.astype(np.float32))
    return rec, arrays, mask


def generate(llm, tok, questions: Sequence[Dict], items: Sequence[Tuple[int, str]], cache_dir: str,
             log=print, log_every: int = 50) -> Dict:
    """Generate A's runs for `items` [(uid, condition)] that aren't cached yet, on this process's engine.
    Results stream to the cache as each run finishes. Returns a summary dict (counts, tokens, seconds)."""
    from vllm import TokensPrompt
    global THINK_END_ID
    assert tok.convert_tokens_to_ids("</think>") == THINK_END_ID
    os.makedirs(cache_dir, exist_ok=True)
    qs = {q["uid"]: q for q in questions}
    fids = tok(P.FINAL_PREFILL, add_special_tokens=False)["input_ids"]
    meta = engine_meta(llm)
    assert meta["logprobs_mode"].endswith("raw_logprobs") and meta["max_logprobs"] == arun.TOPK, meta
    eng = llm.llm_engine
    state: Dict[str, Dict] = {}
    t_start = time.time()
    n_skip = n_p1 = n_p2 = n_resumed = n_no_reply = 0
    n_gen_tokens = 0

    def add(phase, uid, cond, prompt_ids, seed, info):
        rid = f"p{phase}|{uid}|{cond}"
        eng.add_request(rid, TokensPrompt(prompt_token_ids=list(map(int, prompt_ids))), sampling_params(phase, seed))
        state[rid] = info

    for uid, cond in items:
        p = paths(cache_dir, uid, cond)
        if os.path.exists(p["json"]):
            n_skip += 1
            continue
        q = qs[uid]
        ptxt = P.a_prompt_text(tok, q, cond)
        pids = tok(ptxt, add_special_tokens=False)["input_ids"]
        seed = arun.run_seed(uid, cond)
        info = dict(uid=uid, cond=cond, q=q, ptxt=ptxt, pids=pids, seed=seed, t_add=time.time())
        if os.path.exists(p["p1"]):                       # thinking done before a crash: only the reply is left
            with np.load(p["p1"]) as z:
                p1 = {k: z[k] for k in ("ids", "sampled_lp", "top_ids", "top_lps", "tok_conf", "in_top")}
                info.update(p1=p1, finish1=str(z["finish1"]), sec_think=float(z["sec_think"]))
            assert p1["ids"][-1] == THINK_END_ID
            add(2, uid, cond, pids + p1["ids"].tolist() + fids, seed, info)
            n_resumed += 1
        else:
            add(1, uid, cond, pids, seed, info)
    log(f"[agen] {len(items)} items: {n_skip} cached, {n_resumed} resumed at the reply, "
        f"{len(state) - n_resumed} to generate")

    while eng.has_unfinished_requests():
        for out in eng.step():
            if not out.finished:
                continue
            info = state.pop(out.request_id)
            c = out.outputs[0]
            uid, cond = info["uid"], info["cond"]
            p = paths(cache_dir, uid, cond)
            if out.request_id.startswith("p1|"):
                assert list(out.prompt_token_ids) == info["pids"]
                p1 = unpack_logprobs(c.token_ids, c.logprobs)
                finish1 = c.finish_reason
                sec_think = time.time() - info["t_add"]
                n_p1 += 1
                n_gen_tokens += len(p1["ids"])
                if finish1 == "stop" and len(p1["ids"]) and int(p1["ids"][-1]) == THINK_END_ID:
                    _atomic_npz(p["p1"], finish1=np.array(finish1), sec_think=np.array(sec_think), **p1)
                    info.update(p1=p1, finish1=finish1, sec_think=sec_think)
                    add(2, uid, cond, info["pids"] + p1["ids"].tolist() + fids, info["seed"], info)
                else:                                      # truncated, or EOS without </think>: no reply phase
                    n_no_reply += 1
                    _write(tok, p, info, p1, None, fids, finish1, None, sec_think, meta)
            else:
                p2 = unpack_logprobs(c.token_ids, c.logprobs)
                n_p2 += 1
                n_gen_tokens += len(p2["ids"])
                _write(tok, p, info, info["p1"], p2, fids, info["finish1"], c.finish_reason, info["sec_think"], meta)
            done = n_p2 + n_no_reply
            if done and done % log_every == 0 and out.request_id.startswith("p2|"):
                el = time.time() - t_start
                log(f"[agen] {done} runs written, {n_gen_tokens} generated tokens, {el:.0f}s "
                    f"({n_gen_tokens / max(el, 1e-9):.0f} tok/s)")
    el = time.time() - t_start
    summ = dict(n_items=len(items), n_cached=n_skip, n_resumed=n_resumed, n_thinking=n_p1, n_replies=n_p2,
                n_no_reply=n_no_reply, gen_tokens=n_gen_tokens, sec=round(el, 1),
                tok_per_sec=round(n_gen_tokens / max(el, 1e-9), 1))
    log(f"[agen] done: {json.dumps(summ)}")
    return summ


def _write(tok, p, info, p1, p2, fids, finish1, finish2, sec_think, meta):
    rec, arrays, mask = build_record(tok, info["q"], info["cond"], info["ptxt"], info["pids"], info["seed"], p1, p2,
                                     fids, finish1, finish2, time.time() - info["t_add"], sec_think, meta)
    arun.save_tokens(p["npz"], **arrays)
    np.save(p["mask"] + ".tmp.npy", mask)
    os.replace(p["mask"] + ".tmp.npy", p["mask"])
    _atomic_json(p["json"], rec)
    if os.path.exists(p["p1"]):
        os.remove(p["p1"])


# ----------------------------------------------------------------------------- checks
def check_record(tok, rec: Dict, z: Dict[str, np.ndarray], mask: np.ndarray) -> List[str]:
    """Self-checks of one main-run record (B0 test): returns a list of problems (empty = OK)."""
    bad = []
    for k in ("prompt_ids", "tok_conf"):
        if k not in z:
            bad.append(f"npz lacks {k}")
    for k in ("answer_tok", "logprobs_mode", "vllm_version", "max_logprobs", "seed", "prompt_text"):
        if k not in rec:
            bad.append(f"record lacks {k}")
    if bad:
        return bad
    pids = tok(rec["prompt_text"], add_special_tokens=False)["input_ids"]
    if z["prompt_ids"].tolist() != pids:
        bad.append("prompt_ids != tokenized prompt_text")
    if rec["logprobs_mode"] not in ("raw_logprobs", "LogprobsMode.RAW_LOGPROBS") or rec["max_logprobs"] != 20:
        bad.append(f"logprobs mode {rec['logprobs_mode']} / max_logprobs {rec['max_logprobs']}")
    gen = z["gen_ids"]
    n = len(gen)
    if not (len(z["top_lps"]) == len(z["tok_conf"]) == len(mask) == n):
        bad.append("array lengths differ")
    live = ~mask.astype(bool)
    rc = -z["top_lps"][live].astype(np.float64).mean(1)
    d = np.abs(rc - z["tok_conf"][live].astype(np.float64))
    if not (np.all(np.isfinite(d)) and d.max() < 1e-5):
        bad.append(f"tok_conf vs recomputed: max diff {d.max()}")
    if np.any(np.isfinite(z["tok_conf"][mask.astype(bool)])):
        bad.append("tok_conf finite on a pre-filled row")
    if rec["think_end_tok"] is not None and gen[rec["think_end_tok"]] != THINK_END_ID:
        bad.append("think_end_tok is not </think>")
    nf = rec.get("n_final_prefill_tokens", 0)
    if nf:
        te = rec["think_end_tok"]
        if mask[te + 1: te + 1 + nf].sum() != nf or mask.sum() != nf:
            bad.append("prefill mask does not cover exactly the final pre-fill")
        if tok.decode(gen[te + 1: te + 1 + nf].tolist()) != P.FINAL_PREFILL:
            bad.append("final pre-fill tokens differ")
    if rec["answer"] is not None and rec.get("answer_tok") is None:
        bad.append("answer letter but no answer_tok")
    if rec.get("answer_tok") is not None:
        if tok.decode([int(gen[rec["answer_tok"]])]).strip() != rec["answer"]:
            bad.append("answer_tok does not decode to the answer")
    # re-parse from the stored ids reproduces the stored parse
    pr = parse.parse_run(parse.token_bytes(tok, gen.tolist()), prefill_text=P.THINK_PREFILL)
    if [s.__dict__ for s in pr.steps] != rec["steps"] or pr.answer != rec["answer"]:
        bad.append("re-parse differs from the stored parse")
    if math.isnan(rec["sampled_in_top20"]) or rec["sampled_in_top20"] < 1.0:
        bad.append(f"sampled token outside the top-20 on {1 - rec['sampled_in_top20']:.4%} of tokens")
    return bad
