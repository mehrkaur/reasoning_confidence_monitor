"""DeepConf confidence of A, per step (plan section 2; Fu et al., arXiv:2508.15260; code: facebookresearch/deepconf).

Token confidence: C_i = -(1/k) sum_{j=1..k} log p_i(j) over exactly the top k = 20 raw logprobs of generated token i
(deepconf/processors.py:29-34; the offline utils.py:41-50 mean over vLLM's dict is the same for us, because the
sampled token is always inside the raw top-20 at top-k 20). Not rounded (DeepConf rounds to 3 decimals).

Step adaptation (approved plan section 2.2-2.3): DeepConf's 2048-token windows are longer than every step and most
traces, so all windowed scores use w = 32 tokens, with DeepConf's own rules inside the span being scored:
- windows slide with stride 1 (utils.py:116-147); bottom count nb = max(1, int(0.1 * n_windows)), nb = 1 -> minimum;
- a span shorter than w returns its plain mean (utils.py:121-122); the tail is the last min(w, n) tokens
  (utils.py:104-113).
Content tokens: step k's span [tok_start, tok_end) minus the tokens overlapping A's `Step N:` marker (template tokens
that only steps 2..n have; they would bias the scores with step index and length).

Per step k:     dc_mean (= DeepConf group confidence with the step as the group; = Gani et al.'s step DeepConf),
                dc_bottom10, dc_lowest, dc_tail.
Cumulative 1..k (content tokens of steps 1..k concatenated; windows may cross step boundaries):
                dc_cum_mean, dc_cum_bottom10, dc_cum_lowest. At the last step these are the trace-level scores.
Range: bounded below by ln 20 (uniform top-20), unbounded above. Normalized: clip((x - ln 20)/(cap - ln 20), 0, 1)
with ONE cap for all 7 variants: the p99 of the step-level dc_mean over all parsed main-run steps, fixed once after
the main run and before analysis (user decision at check-in 2).
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence

import numpy as np

from . import parse

K = 20
LN_K = math.log(K)          # 2.9957: the minimum of C, reached only by a uniform top-20
W = 32                      # window and tail length (tokens), from our step lengths (plan section 2.2)
BOTTOM = 0.1
VARIANTS = ["dc_mean", "dc_bottom10", "dc_lowest", "dc_tail", "dc_cum_mean", "dc_cum_bottom10", "dc_cum_lowest"]


# ----------------------------------------------------------------------------- token confidence
def token_conf(top_lps: np.ndarray) -> np.ndarray:
    """C_i = -mean of the top-20 logprobs, in float64. Rows are positions; columns the top-20 (any order)."""
    a = np.asarray(top_lps, np.float64)
    assert a.ndim == 2 and a.shape[1] == K, a.shape
    return -a.mean(axis=1)


# ----------------------------------------------------------------------------- window scores
def window_means(c: np.ndarray, w: int = W) -> np.ndarray:
    """Means of every stride-1 window of length w (empty if len(c) < w)."""
    c = np.asarray(c, np.float64)
    if len(c) < w:
        return np.empty(0)
    cs = np.concatenate([[0.0], np.cumsum(c)])
    return (cs[w:] - cs[:-w]) / w


def _bottom(wm: np.ndarray, bottom: float = BOTTOM) -> float:
    nb = max(1, int(len(wm) * bottom))            # DeepConf's count, same float expression
    if nb == 1:
        return float(wm.min())
    return float(np.partition(wm, nb - 1)[:nb].mean())


def span_scores(c: np.ndarray, w: int = W) -> Dict[str, float]:
    """mean, bottom10, lowest, tail and fallback (1 if the span is shorter than w) of one span of token confidences.
    An empty span gives NaN scores."""
    c = np.asarray(c, np.float64)
    n = len(c)
    if n == 0:
        return dict(mean=np.nan, bottom10=np.nan, lowest=np.nan, tail=np.nan, fallback=1)
    mean = float(c.mean())
    tail = float(c[-w:].mean()) if n > w else mean
    if n < w:
        return dict(mean=mean, bottom10=mean, lowest=mean, tail=tail, fallback=1)
    wm = window_means(c, w)
    return dict(mean=mean, bottom10=_bottom(wm), lowest=float(wm.min()), tail=tail, fallback=0)


def prefix_scores(c_all: np.ndarray, ends: Sequence[int], w: int = W) -> List[Dict[str, float]]:
    """mean / bottom10 / lowest / fallback of every prefix c_all[:e] for e in ends (cumulative step scores), sharing
    one cumsum and one set of window means."""
    c_all = np.asarray(c_all, np.float64)
    cs = np.concatenate([[0.0], np.cumsum(c_all)])
    wm_all = window_means(c_all, w)
    out = []
    for e in ends:
        e = int(e)
        if e == 0:
            out.append(dict(mean=np.nan, bottom10=np.nan, lowest=np.nan, fallback=1))
            continue
        mean = float(cs[e] / e)
        if e < w:
            out.append(dict(mean=mean, bottom10=mean, lowest=mean, fallback=1))
            continue
        wm = wm_all[: e - w + 1]
        out.append(dict(mean=mean, bottom10=_bottom(wm), lowest=float(wm.min()), fallback=0))
    return out


# ----------------------------------------------------------------------------- literal port (for tests only)
def deepconf_bottom_window_port(confs: List[float], window_size: int, bottom_percent: float) -> float:
    """Literal port of deepconf/utils.py calculate_bottom_window_confidence (running-sum windows), used only to test
    the vectorized code above. Not used for any reported value."""
    if len(confs) < window_size:
        return float(np.mean(confs))
    window_means_ = []
    current_sum = sum(confs[:window_size])
    window_means_.append(current_sum / window_size)
    for i in range(1, len(confs) - window_size + 1):
        current_sum = current_sum - confs[i - 1] + confs[i + window_size - 1]
        window_means_.append(current_sum / window_size)
    if bottom_percent == -1:
        return float(min(window_means_))
    num_bottom = max(1, int(len(window_means_) * bottom_percent))
    if num_bottom == 1:
        return float(min(window_means_))
    return float(np.mean(np.partition(window_means_, num_bottom - 1)[:num_bottom]))


def deepconf_tail_port(confs: List[float], tail_tokens: int) -> float:
    """Literal port of deepconf/utils.py calculate_tail_confidence."""
    tail = confs[-tail_tokens:] if len(confs) > tail_tokens else confs
    return float(np.mean(tail))


# ----------------------------------------------------------------------------- steps
def marker_tokens(tt: parse.TokenText, thinking_text: str, step: Dict) -> List[int]:
    """Generated-token indices of step `step` that overlap its `Step N:` marker (parse.STEP_RE matched at the step's
    char_start). Step 1's marker is in the pre-filled thinking start, so it normally has none."""
    m = parse.STEP_RE.match(thinking_text, step["char_start"])
    if m is None:
        return []
    a, b = m.start(), m.end()
    return [i for i in range(step["tok_start"], step["tok_end"]) if tt.tok_start[i] < b and tt.tok_end[i] > a]


def content_indices(tok, rec: Dict, gen_ids: Sequence[int], tt: Optional[parse.TokenText] = None) -> List[np.ndarray]:
    """Per step, the generated-token indices DeepConf reads: the step's span minus its marker tokens."""
    if tt is None:
        tt = parse.build_token_text(parse.token_bytes(tok, list(map(int, gen_ids))))
    out = []
    for s in rec["steps"]:
        mk = set(marker_tokens(tt, rec["thinking_text"], s))
        out.append(np.array([i for i in range(s["tok_start"], s["tok_end"]) if i not in mk], np.int64))
    return out


def run_steps(tok, rec: Dict, z: Dict[str, np.ndarray], w: int = W) -> List[Dict]:
    """DeepConf rows (one per step) of one parsed run. z: the run's token arrays (top_lps, gen_ids)."""
    if not rec["parsed_ok"]:
        return []
    te = rec["think_end_tok"]
    gen = z["gen_ids"]
    tt = parse.build_token_text(parse.token_bytes(tok, gen.tolist()))
    cidx = content_indices(tok, rec, gen, tt)
    used = np.concatenate(cidx) if cidx else np.empty(0, np.int64)
    assert used.size == 0 or (used.max() < te and used.min() >= 0), "DeepConf reads a token outside the thinking"
    rows_lps = z["top_lps"][used]
    assert np.all(np.isfinite(rows_lps)), "non-finite logprob on a thinking row"
    c_all = token_conf(rows_lps)                    # content tokens of all steps, in order
    assert c_all.size == 0 or c_all.min() >= LN_K - 1e-4, c_all.min()
    lens = np.array([len(x) for x in cidx])
    ends = np.cumsum(lens)
    cum = prefix_scores(c_all, ends, w)
    rows = []
    n_steps = len(rec["steps"])
    n_tok_cum = 0
    for k, s in enumerate(rec["steps"]):
        c = c_all[ends[k] - lens[k]: ends[k]]
        sc = span_scores(c, w)
        n_tok = s["tok_end"] - s["tok_start"]
        n_tok_cum += n_tok
        rows.append(dict(step=k, k=k + 1, n_steps=n_steps, n_tok=n_tok, n_tok_content=int(lens[k]),
                         n_marker_tok=int(n_tok - lens[k]), n_tok_cum=n_tok_cum, n_tok_content_cum=int(ends[k]),
                         dc_mean=sc["mean"], dc_bottom10=sc["bottom10"], dc_lowest=sc["lowest"], dc_tail=sc["tail"],
                         dc_fallback=int(sc["fallback"]),
                         dc_cum_mean=cum[k]["mean"], dc_cum_bottom10=cum[k]["bottom10"],
                         dc_cum_lowest=cum[k]["lowest"], dc_cum_fallback=int(cum[k]["fallback"])))
    return rows


def steps_frame(tok, cache_dir: str, items, w: int = W):
    """DeepConf per step for [(uid, condition)] in a cache dir -> DataFrame keyed by (uid, condition, step).
    Unparsed runs contribute no rows. CPU only (about 1-2 min for the full run)."""
    import pandas as pd
    from .agen import load_run
    rows = []
    for uid, cond in items:
        rec, z, _ = load_run(cache_dir, uid, cond)
        for r in run_steps(tok, rec, z, w):
            rows.append(dict(uid=rec["uid"], condition=rec["condition"], negative_type=rec["negative_type"], **r))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- normalization and checks
def fix_cap(df) -> float:
    """The single DeepConf cap: p99 (numpy linear interpolation) of the step-level dc_mean over all parsed steps.
    Call once on the main run, after it finishes and before any analysis."""
    x = np.asarray(df["dc_mean"], np.float64)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, 99))


def normalize(x, cap: float):
    """clip((x - ln 20) / (cap - ln 20), 0, 1); NaN stays NaN."""
    assert cap > LN_K
    return np.clip((np.asarray(x, np.float64) - LN_K) / (cap - LN_K), 0.0, 1.0)


def add_normalized(df, cap: float):
    """Adds `<variant>_norm` for all 7 variants (one cap for all) and returns df."""
    for v in VARIANTS:
        df[v + "_norm"] = normalize(df[v], cap)
    return df


def cap_report(df, cap: float) -> Dict:
    """For run_summary.json: the cap, each variant's p99, the share clipped at 0 and 1, and the fallback shares at w
    and at DeepConf's 2048 (from the content lengths)."""
    rep = {"cap": cap, "k": K, "window": W, "ln_k": LN_K, "variants": {}}
    for v in VARIANTS:
        x = np.asarray(df[v], np.float64)
        x = x[np.isfinite(x)]
        rep["variants"][v] = {"p99": float(np.percentile(x, 99)), "share_clipped_hi": float(np.mean(x >= cap)),
                              "share_clipped_lo": float(np.mean(x <= LN_K))}
    rep["fallback_share_step_w"] = float(df["dc_fallback"].mean())
    rep["fallback_share_cum_w"] = float(df["dc_cum_fallback"].mean())
    rep["fallback_share_step_2048"] = float((df["n_tok_content"] < 2048).mean())
    rep["fallback_share_cum_2048"] = float((df["n_tok_content_cum"] < 2048).mean())
    rep["n_steps"] = int(len(df))
    rep["n_empty_content_steps"] = int((df["n_tok_content"] == 0).sum())
    return rep


def check_tok_conf(z: Dict[str, np.ndarray], mask: np.ndarray, tol: float = 1e-5) -> float:
    """Section 9 check on a main-run record: the tok_conf stored at generation time equals the value recomputed from
    the stored top-20 logprobs. Returns the max abs difference over non-pre-filled rows (asserts < tol)."""
    live = ~np.asarray(mask, bool)
    d = np.abs(token_conf(z["top_lps"][live]) - z["tok_conf"][live].astype(np.float64))
    assert np.all(np.isfinite(d)) and d.max() < tol, d.max()
    return float(d.max())
