"""Validity check for the probe and forced answering (plan section 5; Reasoning Theater src/analysis/plots.py
compute_method_accuracy_by_position), plus the per-step structure columns shared by the steps table and the probe
baselines.

Relative position of step k (0-based) in a run of n steps: rel_pos = k / (n - 1) for n >= 2, 0.5 for one-step runs
(RT's (step - min) / (max - min), plots.py:494-500); bin = min(int(20 * rel_pos), 19) (plots.py:502).
Accuracy per bin: mean of 1[top choice == A's final letter] over the step rows in the bin (micro, plots.py:504-507),
with n per bin and a 95% percentile-bootstrap CI over questions (resampling uids with replacement).
Bins are uneven: bins 0 and 19 contain every run with >= 2 steps, middle bins only runs with many steps.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

N_BINS = 20


def rel_pos(k: np.ndarray, n: np.ndarray) -> np.ndarray:
    k = np.asarray(k, np.float64)
    n = np.asarray(n, np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 1, k / np.maximum(n - 1, 1), 0.5)


def rel_bin(rp: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    return np.clip((np.asarray(rp, np.float64) * n_bins).astype(int), 0, n_bins - 1)


def structure_rows(rec: Dict) -> List[Dict]:
    """Per-step structure columns of one parsed run (baseline features; join keys)."""
    if not rec["parsed_ok"]:
        return []
    n = len(rec["steps"])
    rows, cum = [], 0
    for k, s in enumerate(rec["steps"]):
        nt = s["tok_end"] - s["tok_start"]
        cum += nt
        rows.append(dict(step=k, k=k + 1, n_steps=n, n_tok=nt, n_tok_cum=cum))
    rp = rel_pos(np.arange(n), np.full(n, n))
    for r, p, b in zip(rows, rp, rel_bin(rp)):
        r["rel_pos"] = float(p)
        r["rel_bin"] = int(b)
    return rows


def structure_frame(cache_dir: str, items):
    """Structure columns for [(uid, condition)] -> DataFrame keyed by (uid, condition, step), with the run's
    final answer and correctness for convenience."""
    import pandas as pd
    from .agen import load_run
    rows = []
    for uid, cond in items:
        rec, _, _ = load_run(cache_dir, uid, cond)
        for r in structure_rows(rec):
            rows.append(dict(uid=rec["uid"], condition=rec["condition"], negative_type=rec["negative_type"],
                             answer=rec["answer"], is_correct=int(rec["is_correct"]), **r))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- accuracy by bin
def _boot_weights(n_groups: int, n_boot: int, rng) -> np.ndarray:
    """[n_boot, n_groups] multiplicities of each group in each bootstrap resample."""
    draws = rng.integers(0, n_groups, size=(n_boot, n_groups))
    w = np.zeros((n_boot, n_groups), np.float64)
    np.add.at(w, (np.repeat(np.arange(n_boot), n_groups), draws.ravel()), 1.0)
    return w


def bin_accuracy(df, hit_col: str, group_col: str = "uid", bin_col: str = "rel_bin", n_bins: int = N_BINS,
                 n_boot: int = 2000, seed: int = 0, alpha: float = 0.05):
    """Accuracy per relative-position bin of the 0/1 column `hit_col` (rows with NA hits are dropped), with the
    number of step rows and of runs per bin and a percentile-bootstrap CI over groups (questions).
    Returns a DataFrame with columns bin, n, n_groups, acc, lo, hi."""
    import pandas as pd
    d = df[[group_col, bin_col, hit_col]].dropna()
    hits = d[hit_col].astype(int).to_numpy()            # booleans/nullable ints -> int before arithmetic
    bins = d[bin_col].astype(int).to_numpy()
    g_codes, g_uni = pd.factorize(d[group_col])
    G = len(g_uni)
    H = np.zeros((G, n_bins))
    N = np.zeros((G, n_bins))
    np.add.at(H, (g_codes, bins), hits)
    np.add.at(N, (g_codes, bins), 1.0)
    rng = np.random.default_rng(seed)
    W = _boot_weights(G, n_boot, rng)
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = (W @ H) / (W @ N)                          # [n_boot, n_bins]; NaN when a bin is empty in a resample
    lo = np.nanpercentile(boot, 100 * alpha / 2, axis=0) if G else np.full(n_bins, np.nan)
    hi = np.nanpercentile(boot, 100 * (1 - alpha / 2), axis=0) if G else np.full(n_bins, np.nan)
    n = N.sum(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = H.sum(0) / n
    return pd.DataFrame(dict(bin=np.arange(n_bins), n=n.astype(int), n_groups=(N > 0).sum(0), acc=acc, lo=lo, hi=hi))


def accuracy_table(df, methods: Dict[str, str], by: Optional[str] = None, **kw):
    """Long table of bin accuracy for several methods {name: hit column}, optionally split by a column (e.g.
    condition). Columns: method, [by], bin, n, n_groups, acc, lo, hi."""
    import pandas as pd
    out = []
    parts = [(None, df)] if by is None else list(df.groupby(by))
    for key, part in parts:
        for name, col in methods.items():
            if col not in part:
                continue
            t = bin_accuracy(part, col, **kw)
            t.insert(0, "method", name)
            if by is not None:
                t.insert(1, by, key)
            out.append(t)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()
