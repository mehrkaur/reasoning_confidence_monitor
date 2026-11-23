"""Residual-stream activations of A for the attention probe (plan section 3.1), from a separate HF forward pass.

- Model: `Qwen3_5ForCausalLM` (text-only load of A's image-text checkpoint; transformers 5.16.1), bf16, causal sdpa,
  `use_cache=False`, ONE sequence per forward pass with no padding and no attention mask (the torch GatedDeltaNet
  path silently drops `cu_seqlens`, so packed sequences would bleed into each other).
- Input: `prompt_ids + gen_ids[:think_end_tok]`: the prompt and the thinking, excluding `</think>` and the reply, so
  the probe can't read the letter A writes after the thinking. Token ids are fed back exactly (never re-tokenized).
- Layers: the outputs of `model.model.layers[l]` (0-based, = hidden_states[l + 1]; the embedding output is never
  used) for l in LAYERS, the full-attention layers 31..59 (49-94% of the depth). Captured by forward hooks.
- Positions: every token. Activation row t is input position t; step k's last token is row
  n_prompt + tok_end_k - 1.
- Storage: one {act_dir}/{uid}_{cond}.safetensors per run: L31..L59 [n, 5120] bf16, ids [n] int32 (audit), and per
  layer the float64 sum and sum of squares of all values (for fold standardization), plus metadata. Written to a
  temporary name and renamed; existing files are skipped (resume).
- Fidelity: at 64 random generated positions per run, HF log-softmax (lm_head applied at those rows only) is
  compared with vLLM's recorded top-20 and sampled-token logprob; a 1-token shift is the negative control.
"""
from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .agen import MODEL, load_run, prompt_ids_of

LAYERS = [31, 35, 39, 43, 47, 51, 55, 59]
N_FID = 64


def act_path(act_dir: str, uid, cond: str) -> str:
    return os.path.join(act_dir, f"{uid}_{cond}.safetensors")


def fid_path(act_dir: str, uid, cond: str) -> str:
    return os.path.join(act_dir, f"{uid}_{cond}.fid.json")


# ----------------------------------------------------------------------------- model
def load_model(device: str = "cuda"):
    """A's text model in bf16 on `device`. Returns (model, loading_info). Asserts no missing weights and that the
    candidate layers are the full-attention layers."""
    import torch
    from transformers import Qwen3_5ForCausalLM
    model, info = Qwen3_5ForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map={"": device},
                                                     attn_implementation="sdpa", output_loading_info=True)
    model.eval()
    assert not info.get("missing_keys"), info["missing_keys"][:10]
    lt = model.config.layer_types
    assert all(lt[l] == "full_attention" for l in LAYERS), [lt[l] for l in LAYERS]
    assert model.config.num_hidden_layers == 64 and model.config.hidden_size == 5120
    return model, {k: (list(v)[:20] if hasattr(v, "__iter__") and not isinstance(v, str) else v)
                   for k, v in info.items()}


def use_fla_kernel(enable: bool = True):
    """Optional speed-up (plan section 3.1): replace transformers' torch chunk_gated_delta_rule with vLLM's vendored
    flash-linear-attention kernel (same arguments). Off by default; use only after it matches the torch path
    numerically (compare_gdn_paths). Returns the previous function so it can be restored."""
    import transformers.models.qwen3_5.modeling_qwen3_5 as M
    prev = M.torch_chunk_gated_delta_rule
    if not enable:
        return prev
    from vllm.third_party.flash_linear_attention.ops.chunk import chunk_gated_delta_rule as fla_chunk

    def fla_path(query, key, value, g, beta, chunk_size=64, initial_state=None, output_final_state=False,
                 use_qk_l2norm_in_kernel=False, **kwargs):
        return fla_chunk(query, key, value, g, beta, initial_state=initial_state,
                         output_final_state=output_final_state, use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel)

    M.torch_chunk_gated_delta_rule = fla_path
    return prev


class _Hooks:
    def __init__(self, model, layers):
        self.out = {}
        self.handles = [model.model.layers[l].register_forward_hook(self._make(l)) for l in layers]

    def _make(self, l):
        def hook(mod, inp, out):
            h = out[0] if isinstance(out, (tuple, list)) else out
            self.out[l] = h[0].detach()                      # [n, d], batch of one
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()


def forward(model, ids: Sequence[int], layers: Sequence[int] = LAYERS, rows: Optional[np.ndarray] = None):
    """One forward pass over `ids`. Returns ({layer: [n, d] bf16 on GPU}, log-softmax [len(rows), V] float32 at the
    given input rows (or None))."""
    import torch
    dev = next(model.parameters()).device
    x = torch.as_tensor(np.asarray(ids, np.int64), device=dev)[None]
    hk = _Hooks(model, layers)
    try:
        with torch.no_grad():
            out = model.model(input_ids=x, use_cache=False)
            lsm = None
            if rows is not None and len(rows):
                h = out.last_hidden_state[0, torch.as_tensor(rows, device=dev)]   # after the final norm
                lsm = torch.log_softmax(model.lm_head(h).float(), dim=-1)
    finally:
        hk.remove()
    return hk.out, lsm


def fidelity(lsm_pos, lsm_neg, gen_idx: np.ndarray, z: Dict[str, np.ndarray]) -> Dict:
    """Compare HF log-softmax at the rows predicting gen tokens `gen_idx` (lsm_pos) and at the rows one later
    (lsm_neg, the negative control) with vLLM's recorded logprobs."""
    import torch
    gen = torch.as_tensor(z["gen_ids"][gen_idx].astype(np.int64), device=lsm_pos.device)
    tids = torch.as_tensor(z["top_ids"][gen_idx].astype(np.int64), device=lsm_pos.device)
    slp = z["sampled_lp"][gen_idx].astype(np.float64)
    tlp = z["top_lps"][gen_idx].astype(np.float64)
    gap = tlp[:, 0] - tlp[:, 1]                  # vLLM's top-1 minus top-2 logprob: near-ties can flip in bf16
    clear = gap > 0.1
    res = {}
    for name, L in (("pos", lsm_pos), ("neg", lsm_neg)):
        top1 = L.argmax(-1).cpu().numpy()
        lp_s = L.gather(1, gen[:, None])[:, 0].double().cpu().numpy()
        lp_t = L.gather(1, tids).double().cpu().numpy()
        d_s = np.abs(lp_s - slp)
        d_t = np.abs(lp_t - tlp)
        agree = top1 == z["top_ids"][gen_idx, 0]
        res[name] = dict(top1_agree=float(np.mean(agree)), n_clear=int(clear.sum()),
                         top1_agree_clear=float(np.mean(agree[clear])) if clear.any() else float("nan"),
                         top1_in_vllm_top2=float(np.mean(agree | (top1 == z["top_ids"][gen_idx, 1]))),
                         med_abs_dlp=float(np.median(d_s)), mean_abs_dlp=float(np.mean(d_s)),
                         max_abs_dlp=float(np.max(d_s)), mean_abs_dlp_top20=float(np.mean(d_t)))
    return res


# ----------------------------------------------------------------------------- extraction
def extract(model, tok, cache_dir: str, items: Sequence[Tuple[int, str]], act_dir: str,
            layers: Sequence[int] = LAYERS, n_fid: int = N_FID, log=print, log_every: int = 25) -> Dict:
    """Activations (and the fidelity check) for every parsed run in `items` not yet in act_dir. One GPU; run one
    process per GPU on shards. Returns a summary (runs, tokens, seconds, throughput, fidelity aggregates)."""
    import torch
    from safetensors.torch import save_file
    os.makedirs(act_dir, exist_ok=True)
    n_done = n_skip = n_unparsed = 0
    tokens = 0
    t0 = time.time()
    t_fwd = t_io = 0.0
    fids = []
    for uid, cond in items:
        ap = act_path(act_dir, uid, cond)
        if os.path.exists(ap):
            n_skip += 1
            continue
        rec, z, _ = load_run(cache_dir, uid, cond)
        if not rec["parsed_ok"]:
            n_unparsed += 1
            continue
        te = int(rec["think_end_tok"])
        pids = prompt_ids_of(tok, rec, z)
        ids = pids + z["gen_ids"][:te].tolist()
        n_p = len(pids)
        rng = np.random.default_rng(int(uid) * 10 + {"none": 0, "helpful": 1, "unhelpful": 2}[cond])
        gen_idx = np.sort(rng.choice(te, size=min(n_fid, te), replace=False))   # gen index i in [0, te)
        rows_pos = n_p + gen_idx - 1                       # the row whose logits produced gen token i
        rows = np.concatenate([rows_pos, rows_pos + 1])    # + the 1-token-shift negative control
        torch.cuda.synchronize()
        ta = time.time()
        acts, lsm = forward(model, ids, layers, rows)
        torch.cuda.synchronize()
        tb = time.time()
        fid = fidelity(lsm[: len(gen_idx)], lsm[len(gen_idx):], gen_idx, z)
        tensors = {"ids": torch.as_tensor(np.asarray(ids, np.int32))}
        for l in layers:
            a = acts[l]
            assert a.shape == (len(ids), model.config.hidden_size) and a.dtype == torch.bfloat16
            tensors[f"sum_L{l}"] = torch.sum(a, dtype=torch.float64).reshape(1).cpu()
            tensors[f"sumsq_L{l}"] = torch.sum(a.float() ** 2, dtype=torch.float64).reshape(1).cpu()
            tensors[f"L{l}"] = a.cpu().contiguous()
        meta = dict(uid=str(uid), condition=cond, n_prompt=str(n_p), think_end_tok=str(te), n=str(len(ids)),
                    layers=",".join(map(str, layers)), model=MODEL, dtype="bfloat16")
        tmp = ap + ".tmp"
        save_file(tensors, tmp, metadata=meta)
        os.replace(tmp, ap)
        rec_f = dict(uid=uid, condition=cond, n_tokens=len(ids), n_prompt=n_p, n_fid=int(len(gen_idx)),
                     sec_forward=round(tb - ta, 3), **{f"{k}_{m}": v for k, d in fid.items() for m, v in d.items()})
        with open(fid_path(act_dir, uid, cond) + ".tmp", "w") as f:
            json.dump(rec_f, f)
        os.replace(fid_path(act_dir, uid, cond) + ".tmp", fid_path(act_dir, uid, cond))
        tc = time.time()
        t_fwd += tb - ta
        t_io += tc - tb
        tokens += len(ids)
        fids.append(rec_f)
        n_done += 1
        del acts, lsm, tensors
        if n_done % log_every == 0:
            log(f"[act] {n_done} runs, {tokens} tokens, forward {tokens / max(t_fwd, 1e-9):.0f} tok/s, "
                f"io {t_io:.0f}s, wall {time.time() - t0:.0f}s")
    el = time.time() - t0
    summ = dict(n_done=n_done, n_cached=n_skip, n_unparsed=n_unparsed, tokens=tokens, sec=round(el, 1),
                sec_forward=round(t_fwd, 1), sec_io=round(t_io, 1),
                fwd_tok_per_sec=round(tokens / max(t_fwd, 1e-9), 1), wall_tok_per_sec=round(tokens / max(el, 1e-9), 1))
    if fids:
        summ.update(fidelity_summary(fids))
    log(f"[act] done: {json.dumps(summ)}")
    return summ


def fidelity_summary(fids: List[Dict]) -> Dict:
    """Pooled fidelity over runs (weighted by positions)."""
    w = np.array([f["n_fid"] for f in fids], float)
    agg = lambda k: float(np.sum(w * np.array([f[k] for f in fids])) / w.sum())
    wc = np.array([f["pos_n_clear"] for f in fids], float)
    clear = float(np.nansum(wc * np.array([f["pos_top1_agree_clear"] for f in fids])) / max(wc.sum(), 1))
    return dict(fid_runs=len(fids), fid_positions=int(w.sum()), fid_top1_agree_clear_gap01=clear,
                fid_clear_positions=int(wc.sum()), fid_top1_in_vllm_top2=agg("pos_top1_in_vllm_top2"),
                fid_top1_agree=agg("pos_top1_agree"), fid_med_abs_dlp_median_of_runs=float(np.median(
                    [f["pos_med_abs_dlp"] for f in fids])), fid_mean_abs_dlp=agg("pos_mean_abs_dlp"),
                fid_max_abs_dlp=float(max(f["pos_max_abs_dlp"] for f in fids)),
                fid_mean_abs_dlp_top20=agg("pos_mean_abs_dlp_top20"),
                neg_top1_agree=agg("neg_top1_agree"), neg_med_abs_dlp_median_of_runs=float(np.median(
                    [f["neg_med_abs_dlp"] for f in fids])))


def load_fidelity(act_dir: str, items) -> List[Dict]:
    out = []
    for u, c in items:
        p = fid_path(act_dir, u, c)
        if os.path.exists(p):
            out.append(json.load(open(p)))
    return out


def check_file(tok, cache_dir: str, act_dir: str, uid, cond: str, layers: Sequence[int] = LAYERS) -> List[str]:
    """The stored ids equal prompt_ids + gen_ids[:think_end_tok] and every layer has the right shape and finite
    values (spot check)."""
    from safetensors import safe_open
    rec, z, _ = load_run(cache_dir, uid, cond)
    want = prompt_ids_of(tok, rec, z) + z["gen_ids"][: rec["think_end_tok"]].tolist()
    bad = []
    with safe_open(act_path(act_dir, uid, cond), framework="pt") as f:
        ids = f.get_tensor("ids").tolist()
        if ids != want:
            bad.append("ids differ from the record")
        meta = f.metadata()
        if int(meta["n_prompt"]) != rec["n_prompt_tokens"] or int(meta["think_end_tok"]) != rec["think_end_tok"]:
            bad.append("metadata")
        for l in layers:
            sl = f.get_slice(f"L{l}")
            if list(sl.get_shape()) != [len(want), 5120]:
                bad.append(f"L{l} shape {sl.get_shape()}")
        x = f.get_tensor(f"L{layers[0]}").float()
        if not bool(x.isfinite().all()):
            bad.append("non-finite activations")
    return bad
