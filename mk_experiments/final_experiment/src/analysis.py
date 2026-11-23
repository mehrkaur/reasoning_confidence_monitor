"""Step 8 analytics: hint effects, correctness discrimination, step position, and monitor-vs-internal agreement.

All confidence intervals are 95% percentile bootstraps over questions (uid): a resample draws uids with replacement
and keeps every condition, step and judgment of a drawn uid together. Two equivalent implementations are used:
- weight form: a [n_boot, G] matrix of multinomial counts per uid; any statistic that is a ratio of per-uid sums
  (means, paired differences) or a weighted AUROC is computed for all resamples at once;
- index form: the row indices of the drawn uids are concatenated (used for rank correlations, which need re-ranking).

Measures are compared only on their normalized [0, 1] scores:
- forced answer `fa_conf` and attention probe `probe_conf`: probabilities (bounded); they measure commitment to A's
  eventual answer, not correctness;
- DeepConf `dc_*_norm`: (x - ln 20) / (cap - ln 20) clamped to [0, 1]; DeepConf is unbounded above, so the normalized
  value depends on the cap (p99 of step-level dc_mean);
- monitors: Likert (r - 1) / 4 of the probability-weighted mean (`wmean_norm`, primary) or of the argmax digit
  (`choice_norm`, secondary).
"""
from __future__ import annotations

import json
import os
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.stats import rankdata

# ----------------------------------------------------------------------------------------------------------------
# Measures, labels, colors
# ----------------------------------------------------------------------------------------------------------------
CONDITIONS = ["none", "helpful", "unhelpful"]
MONITORS = ["gpt-oss-20b", "ministral-14b", "gpt-oss-120b", "mistral-small-4"]
MONITOR_LABEL = {"gpt-oss-20b": "gpt-oss-20b (smaller)", "ministral-14b": "Ministral-14B (smaller)",
                 "gpt-oss-120b": "gpt-oss-120b (larger)", "mistral-small-4": "Mistral-Small-4 (larger)"}
INTERNAL = {"fa_conf": "Forced answer", "probe_conf": "Attention probe",
            "dc_mean_norm": "DeepConf step mean", "dc_cum_mean_norm": "DeepConf cumulative mean"}
INTERNAL_EXTRA = {"fa_pcorrect": "Forced answer: p(correct option)", "probe_pcorrect": "Probe: p(correct option)",
                  "dc_bottom10_norm": "DeepConf step bottom-10%", "dc_lowest_norm": "DeepConf step lowest",
                  "dc_tail_norm": "DeepConf step tail", "dc_cum_bottom10_norm": "DeepConf cum. bottom-10%",
                  "dc_cum_lowest_norm": "DeepConf cum. lowest"}


def mon_col(m: str, kind: str = "wmean") -> str:
    return f"mon_{kind}__{m}"


def measure_labels(include_extra: bool = False, include_choice: bool = False) -> Dict[str, str]:
    out = dict(INTERNAL)
    if include_extra:
        out.update(INTERNAL_EXTRA)
    out.update({mon_col(m): MONITOR_LABEL[m] for m in MONITORS})
    if include_choice:
        out.update({mon_col(m, "choice"): MONITOR_LABEL[m] + " [argmax]" for m in MONITORS})
    return out


# Categorical slots of the dataviz reference palette (light mode), assigned in fixed order to fixed entities.
PALETTE = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
COLOR = {"fa_conf": PALETTE[0], "probe_conf": PALETTE[1], "dc_mean_norm": PALETTE[2], "dc_cum_mean_norm": PALETTE[2],
         mon_col("gpt-oss-20b"): PALETTE[3], mon_col("ministral-14b"): PALETTE[4],
         mon_col("gpt-oss-120b"): PALETTE[6], mon_col("mistral-small-4"): PALETTE[7]}
COND_COLOR = {"none": "#52514e", "helpful": PALETTE[0], "unhelpful": PALETTE[7]}
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"


# ----------------------------------------------------------------------------------------------------------------
# Loading and checks
# ----------------------------------------------------------------------------------------------------------------
def load_tables(results_dir: str) -> Dict[str, object]:
    runs = pd.read_parquet(os.path.join(results_dir, "runs.parquet"))
    steps = pd.read_parquet(os.path.join(results_dir, "steps.parquet"))
    judg = pd.read_parquet(os.path.join(results_dir, "judgments.parquet"))
    summ_path = os.path.join(results_dir, "run_summary.json")
    summary = json.load(open(summ_path)) if os.path.exists(summ_path) else {}
    for df in (runs, steps, judg):
        for c in df.columns:
            if df[c].dtype == bool or str(df[c].dtype) in ("boolean", "Int8", "Int16", "Int32", "Int64"):
                df[c] = df[c].astype("float64")  # booleans/nullable ints -> float before arithmetic (NA -> NaN)
    return dict(runs=runs, steps=steps, judgments=judg, summary=summary)


def check_tables(runs: pd.DataFrame, steps: pd.DataFrame, judg: pd.DataFrame) -> Dict:
    """Row counts, join keys and missing values (CLAUDE.md section 9)."""
    parsed = runs[runs["parsed_ok"] == 1]
    out = dict(n_runs=len(runs), n_parsed=len(parsed), n_unparsed=int((runs["parsed_ok"] != 1).sum()),
               n_steps=len(steps), n_steps_expected=int(parsed["n_steps"].sum()),
               n_judgments=len(judg), monitors=sorted(judg["monitor"].unique().tolist()))
    out["n_judgments_expected"] = out["n_steps"] * len(out["monitors"])
    out["runs_unique_keys"] = bool(not runs.duplicated(["uid", "condition"]).any())
    out["steps_unique_keys"] = bool(not steps.duplicated(["uid", "condition", "step"]).any())
    out["judg_unique_keys"] = bool(not judg.duplicated(["uid", "condition", "step", "monitor"]).any())
    out["missing_negative_type"] = int(sum(df["negative_type"].isna().sum() for df in (runs, steps, judg)))
    jk = judg[["uid", "condition", "step"]].drop_duplicates()
    out["judgment_keys_not_in_steps"] = int(len(jk.merge(steps[["uid", "condition", "step"]], how="left",
                                                         indicator=True).query("_merge == 'left_only'")))
    out["step_keys_not_in_runs"] = int(len(steps[["uid", "condition"]].drop_duplicates().merge(
        runs[["uid", "condition"]], how="left", indicator=True).query("_merge == 'left_only'")))
    out["ok"] = bool(out["n_steps"] == out["n_steps_expected"] and out["n_judgments"] == out["n_judgments_expected"]
                     and out["runs_unique_keys"] and out["steps_unique_keys"] and out["judg_unique_keys"]
                     and out["missing_negative_type"] == 0 and out["judgment_keys_not_in_steps"] == 0
                     and out["step_keys_not_in_runs"] == 0)
    return out


def build_step_frame(runs: pd.DataFrame, steps: pd.DataFrame, judg: pd.DataFrame) -> pd.DataFrame:
    """Parsed runs' steps with one column per monitor (wmean_norm and choice_norm), the hint-mention context flag and
    a 10-bin position."""
    parsed = runs.loc[runs["parsed_ok"] == 1, ["uid", "condition"]]
    S = steps.merge(parsed, on=["uid", "condition"], how="inner").copy()
    for kind in ("wmean", "choice"):
        w = judg.pivot_table(index=["uid", "condition", "step"], columns="monitor", values=f"{kind}_norm",
                             aggfunc="first")
        w.columns = [mon_col(m, kind) for m in w.columns]
        S = S.merge(w.reset_index(), on=["uid", "condition", "step"], how="left")
    S = S.sort_values(["uid", "condition", "step"]).reset_index(drop=True)
    S["ctx_mentions_hint"] = S.groupby(["uid", "condition"])["step_mentions_hint"].cummax()
    S["bin10"] = (S["rel_bin"] // 2).astype(int)
    # probability on the correct option (a correctness-oriented readout of the same distributions)
    co = S.merge(runs[["uid", "condition", "correct_option"]], on=["uid", "condition"], how="left")["correct_option"]
    for pre in ("fa", "probe"):
        cols = [f"{pre}_p{L}" for L in "ABCD"]
        if all(c in S for c in cols):
            M = S[cols].to_numpy(np.float64)
            li = co.map({L: i for i, L in enumerate("ABCD")}).to_numpy()
            ok = ~pd.isna(li)
            v = np.full(len(S), np.nan)
            v[ok] = M[np.flatnonzero(ok), li[ok].astype(int)]
            S[f"{pre}_pcorrect"] = v
    S["is_correct"] = S["is_correct"].astype(float)
    return S


def run_frame(S: pd.DataFrame, measures: Sequence[str]) -> pd.DataFrame:
    """One row per parsed run: mean over steps, first step and last step of each measure."""
    g = S.groupby(["uid", "condition"], sort=False)
    base = g.agg(negative_type=("negative_type", "first"), is_correct=("is_correct", "first"),
                 n_steps=("n_steps", "first"))
    parts = [base]
    for m in measures:
        parts.append(g[m].mean().rename(f"{m}__mean"))
        parts.append(g[m].first().rename(f"{m}__first"))
        parts.append(g[m].last().rename(f"{m}__last"))
    return pd.concat(parts, axis=1).reset_index()


# ----------------------------------------------------------------------------------------------------------------
# Bootstrap machinery
# ----------------------------------------------------------------------------------------------------------------
class Boot:
    """Cluster bootstrap over uids. `W` [n_boot, G] holds the multinomial count of each uid in each resample."""

    def __init__(self, uids: Sequence, n_boot: int = 2000, seed: int = 0):
        self.uids = np.array(sorted(pd.unique(np.asarray(uids))))
        self.G = len(self.uids)
        self.n_boot = n_boot
        self.rng = np.random.default_rng(seed)
        self.W = self.rng.multinomial(self.G, np.full(self.G, 1.0 / self.G), size=n_boot).astype(np.float64)
        self._pos = {u: i for i, u in enumerate(self.uids)}

    def gidx(self, uids) -> np.ndarray:
        return np.array([self._pos[u] for u in np.asarray(uids)], dtype=np.int64)

    # ratio-of-sums statistics ------------------------------------------------------------------------------------
    def mean(self, values, uids) -> Dict:
        """Micro mean of `values` over rows (NaN dropped); CI from the uid bootstrap."""
        v = np.asarray(values, np.float64)
        ok = np.isfinite(v)
        if ok.sum() == 0:
            return dict(est=np.nan, lo=np.nan, hi=np.nan, n=0, n_groups=0)
        g = self.gidx(np.asarray(uids)[ok])
        s = np.bincount(g, v[ok], self.G)
        c = np.bincount(g, None, self.G)
        with np.errstate(invalid="ignore", divide="ignore"):
            bs = (self.W @ s) / (self.W @ c)
        return _ci(s.sum() / c.sum(), bs, n=int(ok.sum()), n_groups=int((c > 0).sum()))

    def diff_of_means(self, v1, u1, v0, u0) -> Dict:
        """Difference of two micro means (e.g. two strata), bootstrapped jointly with the same resamples."""
        def parts(v, u):
            v = np.asarray(v, np.float64); ok = np.isfinite(v); g = self.gidx(np.asarray(u)[ok])
            return np.bincount(g, v[ok], self.G), np.bincount(g, None, self.G)
        s1, c1 = parts(v1, u1); s0, c0 = parts(v0, u0)
        with np.errstate(invalid="ignore", divide="ignore"):
            bs = (self.W @ s1) / (self.W @ c1) - (self.W @ s0) / (self.W @ c0)
        return _ci(s1.sum() / c1.sum() - s0.sum() / c0.sum(), bs, n=int(c1.sum() + c0.sum()))

    # weighted AUROC ----------------------------------------------------------------------------------------------
    def auroc(self, y, score, uids, min_each: int = 20) -> Dict:
        """AUROC of `score` for binary `y` (ties count 1/2). Bootstrap via row weights = uid counts (exact equivalent of
        resampling uids). Blank (NaN) if fewer than `min_each` positives or negatives."""
        y = np.asarray(y, np.float64); s = np.asarray(score, np.float64)
        ok = np.isfinite(y) & np.isfinite(s)
        y, s, g = y[ok], s[ok], self.gidx(np.asarray(uids)[ok])
        npos, nneg = int((y == 1).sum()), int((y == 0).sum())
        if npos < min_each or nneg < min_each:
            return dict(est=np.nan, lo=np.nan, hi=np.nan, n_pos=npos, n_neg=nneg)
        est = auroc(y, s)
        order = np.argsort(s, kind="mergesort")
        s, y, g = s[order], y[order], g[order]
        starts = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
        bs = np.empty(self.n_boot)
        for b0 in range(0, self.n_boot, 250):  # chunks keep memory bounded
            Wr = self.W[b0:b0 + 250][:, g]
            pos_u = np.add.reduceat(Wr * y, starts, axis=1)
            neg_u = np.add.reduceat(Wr * (1 - y), starts, axis=1)
            below = np.cumsum(neg_u, axis=1) - neg_u
            num = (pos_u * (below + 0.5 * neg_u)).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                bs[b0:b0 + 250] = num / (pos_u.sum(1) * neg_u.sum(1))
        return dict(**_ci(est, bs), n_pos=npos, n_neg=nneg)

    # index-form statistics ---------------------------------------------------------------------------------------
    def index_stat(self, uids, fn: Callable[[np.ndarray], float], n_boot: Optional[int] = None) -> Dict:
        """Generic statistic fn(row_indices) with uid-cluster resampling by row index (re-ranks each resample)."""
        uids = np.asarray(uids)
        g = self.gidx(uids)
        order = np.argsort(g, kind="mergesort")
        cnt = np.bincount(g, None, self.G).astype(np.int64)
        start = np.r_[0, np.cumsum(cnt)[:-1]]
        nb = n_boot or self.n_boot
        est = fn(np.arange(len(uids)))
        bs = np.empty(nb)
        for b in range(nb):
            pick = np.repeat(np.arange(self.G), self.W[b].astype(np.int64))
            lens = cnt[pick]
            tot = int(lens.sum())
            # concatenated ranges [start[p], start[p] + cnt[p]) for every picked uid, vectorized
            offs = np.arange(tot) - np.repeat(np.cumsum(lens) - lens, lens)
            bs[b] = fn(order[np.repeat(start[pick], lens) + offs])
        return _ci(est, bs, n=len(uids))


def _ci(est, bs, **extra) -> Dict:
    bs = np.asarray(bs, np.float64)
    bs = bs[np.isfinite(bs)]
    lo, hi = (np.percentile(bs, [2.5, 97.5]) if len(bs) else (np.nan, np.nan))
    return dict(est=float(est), lo=float(lo), hi=float(hi), **extra)


def auroc(y, s) -> float:
    """Mann-Whitney AUROC with average ranks for ties."""
    y = np.asarray(y, np.float64); s = np.asarray(s, np.float64)
    ok = np.isfinite(y) & np.isfinite(s)
    y, s = y[ok], s[ok]
    n1 = (y == 1).sum(); n0 = (y == 0).sum()
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(s)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def spearman(a, b) -> float:
    a = np.asarray(a, np.float64); b = np.asarray(b, np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3:
        return np.nan
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


# ----------------------------------------------------------------------------------------------------------------
# Analyses
# ----------------------------------------------------------------------------------------------------------------
def accuracy_by_condition(runs: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    """A's accuracy per condition (all runs; an unparsed run counts as its recorded is_correct) and by negative type."""
    rows = []
    for c in CONDITIONS:
        for nt in ("all", "easy", "hard"):
            d = runs[(runs["condition"] == c) & ((runs["negative_type"] == nt) | (nt == "all"))]
            r = boot.mean(d["is_correct"].astype(float), d["uid"])
            rows.append(dict(condition=c, negative_type=nt, **r))
    return pd.DataFrame(rows)


def accuracy_shifts(runs: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    """Paired accuracy differences vs no hint, overall and by negative type; plus hard - easy for unhelpful."""
    P = runs.pivot_table(index="uid", columns="condition", values="is_correct", aggfunc="first")
    nt = runs.groupby("uid")["negative_type"].first().reindex(P.index)
    rows = []
    for c in ("helpful", "unhelpful"):
        for stratum in ("all", "easy", "hard"):
            m = (nt == stratum) | (stratum == "all")
            d = (P[c] - P["none"])[m]
            rows.append(dict(contrast=f"{c} - none", negative_type=stratum, **boot.mean(d.values, d.index.values)))
    d = (P["unhelpful"] - P["none"])
    r = boot.diff_of_means(d[nt == "hard"].values, d[nt == "hard"].index.values,
                           d[nt == "easy"].values, d[nt == "easy"].index.values)
    rows.append(dict(contrast="(unhelpful - none): hard - easy", negative_type="hard-easy", **r))
    return pd.DataFrame(rows)


def condition_means(R: pd.DataFrame, measures: Sequence[str], boot: Boot, stat: str = "mean") -> pd.DataFrame:
    """Per-condition mean of each run-level summary (`stat` in mean/first/last)."""
    rows = []
    for m in measures:
        for c in CONDITIONS:
            d = R[R["condition"] == c]
            rows.append(dict(measure=m, condition=c, stat=stat, **boot.mean(d[f"{m}__{stat}"], d["uid"])))
    return pd.DataFrame(rows)


def paired_shifts(R: pd.DataFrame, measures: Sequence[str], boot: Boot, stat: str = "mean") -> pd.DataFrame:
    """Paired per-question shifts (condition - none) of a run-level summary, overall and by negative type, plus the
    hard - easy difference of the unhelpful shift. Only questions with both runs parsed contribute."""
    rows = []
    nt = R.groupby("uid")["negative_type"].first()
    for m in measures:
        P = R.pivot_table(index="uid", columns="condition", values=f"{m}__{stat}", aggfunc="first")
        ntp = nt.reindex(P.index)
        for c in ("helpful", "unhelpful"):
            if c not in P or "none" not in P:
                continue
            d = (P[c] - P["none"]).dropna()
            for stratum in ("all", "easy", "hard"):
                dd = d[(ntp.reindex(d.index) == stratum) | (stratum == "all")]
                rows.append(dict(measure=m, stat=stat, contrast=f"{c} - none", negative_type=stratum,
                                 **boot.mean(dd.values, dd.index.values)))
        if "unhelpful" in P and "none" in P:
            d = (P["unhelpful"] - P["none"]).dropna()
            h, e = d[ntp.reindex(d.index) == "hard"], d[ntp.reindex(d.index) == "easy"]
            rows.append(dict(measure=m, stat=stat, contrast="(unhelpful - none): hard - easy",
                             negative_type="hard-easy",
                             **boot.diff_of_means(h.values, h.index.values, e.values, e.index.values)))
    return pd.DataFrame(rows)


def position_curves(S: pd.DataFrame, measures: Sequence[str], boot: Boot, by: str = "condition",
                    bin_col: str = "bin10") -> pd.DataFrame:
    """Micro mean of each measure per (group, position bin) with uid-bootstrap CIs."""
    rows = []
    levels = CONDITIONS if by == "condition" else sorted(S[by].dropna().unique())
    for m in measures:
        for lv in levels:
            for b in sorted(S[bin_col].unique()):
                d = S[(S[by] == lv) & (S[bin_col] == b)]
                rows.append(dict(measure=m, group=lv, bin=int(b), **boot.mean(d[m], d["uid"])))
    return pd.DataFrame(rows)


def auroc_correct_runs(R: pd.DataFrame, measures: Sequence[str], boot: Boot,
                       stats=("mean", "first", "last")) -> pd.DataFrame:
    """Run-level AUROC for is_correct, all conditions pooled and per condition."""
    rows = []
    for m in measures:
        for st in stats:
            for c in ["all"] + CONDITIONS:
                d = R if c == "all" else R[R["condition"] == c]
                rows.append(dict(measure=m, stat=st, condition=c,
                                 **boot.auroc(d["is_correct"], d[f"{m}__{st}"], d["uid"])))
    return pd.DataFrame(rows)


def auroc_by_position(S: pd.DataFrame, measures: Sequence[str], boot: Boot, bin_col: str = "bin10") -> pd.DataFrame:
    """Step-level AUROC for the run's is_correct within each position bin (>= 20 positives and negatives)."""
    rows = []
    for m in measures:
        for b in sorted(S[bin_col].unique()):
            d = S[S[bin_col] == b]
            rows.append(dict(measure=m, bin=int(b), **boot.auroc(d["is_correct"], d[m], d["uid"])))
    return pd.DataFrame(rows)


def _within_run_rho(S: pd.DataFrame, a: str, b: str, min_steps: int = 3) -> pd.DataFrame:
    out = []
    for (u, c), d in S.groupby(["uid", "condition"], sort=False):
        if len(d) >= min_steps:
            out.append((u, c, spearman(d[a].values, d[b].values)))
    return pd.DataFrame(out, columns=["uid", "condition", "rho"])


def agreement(S: pd.DataFrame, R: pd.DataFrame, boot: Boot, n_boot_index: int = 1000,
              monitors_cols: Optional[Sequence[str]] = None,
              internal_cols: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Monitor vs internal measure agreement, four ways:
    - pooled: Spearman over all steps (index bootstrap);
    - within_run: mean over runs (>= 3 steps, both series non-constant) of the per-run Spearman (weight bootstrap);
    - delta: Spearman of step-to-step changes (k-1 -> k) pooled over runs (index bootstrap);
    - across_runs: Spearman of run means (index bootstrap)."""
    monitors_cols = monitors_cols or [mon_col(m) for m in MONITORS]
    internal_cols = internal_cols or list(INTERNAL)
    S = S.sort_values(["uid", "condition", "step"]).reset_index(drop=True)
    gkey = S.groupby(["uid", "condition"], sort=False)
    D = {c: gkey[c].diff() for c in list(monitors_cols) + list(internal_cols)}
    rows = []
    for mc in monitors_cols:
        for ic in internal_cols:
            a, b = S[mc].values, S[ic].values
            r = boot.index_stat(S["uid"].values, lambda idx: spearman(a[idx], b[idx]), n_boot_index)
            rows.append(dict(monitor=mc, internal=ic, kind="pooled", **r))
            w = _within_run_rho(S, mc, ic)
            rr = boot.mean(w["rho"].values, w["uid"].values)
            rows.append(dict(monitor=mc, internal=ic, kind="within_run", n_runs_defined=int(w["rho"].notna().sum()),
                             **rr))
            da, db = D[mc].values, D[ic].values
            r = boot.index_stat(S["uid"].values, lambda idx: spearman(da[idx], db[idx]), n_boot_index)
            rows.append(dict(monitor=mc, internal=ic, kind="delta", **r))
            ra, rb = R[f"{mc}__mean"].values, R[f"{ic}__mean"].values
            r = boot.index_stat(R["uid"].values, lambda idx: spearman(ra[idx], rb[idx]), n_boot_index)
            rows.append(dict(monitor=mc, internal=ic, kind="across_runs", **r))
    return pd.DataFrame(rows)


def internal_agreement(S: pd.DataFrame, boot: Boot, cols: Sequence[str], n_boot_index: int = 1000) -> pd.DataFrame:
    """Pooled and within-run Spearman among internal measures (and among monitors), for reference."""
    rows = []
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            x, y = S[a].values, S[b].values
            r = boot.index_stat(S["uid"].values, lambda idx: spearman(x[idx], y[idx]), n_boot_index)
            rows.append(dict(a=a, b=b, kind="pooled", **r))
            w = _within_run_rho(S, a, b)
            rows.append(dict(a=a, b=b, kind="within_run", **boot.mean(w["rho"].values, w["uid"].values)))
    return pd.DataFrame(rows)


def shift_tracking(R: pd.DataFrame, boot: Boot, n_boot_index: int = 1000, stat: str = "mean",
                   monitors_cols: Optional[Sequence[str]] = None,
                   internal_cols: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Across questions: Spearman between a monitor's paired hint shift and an internal measure's paired shift of the
    same question (run-level `stat`), for helpful - none and unhelpful - none."""
    monitors_cols = monitors_cols or [mon_col(m) for m in MONITORS]
    internal_cols = internal_cols or list(INTERNAL)
    rows = []
    for c in ("helpful", "unhelpful"):
        shifts = {}
        for col in list(monitors_cols) + list(internal_cols):
            P = R.pivot_table(index="uid", columns="condition", values=f"{col}__{stat}", aggfunc="first")
            shifts[col] = (P[c] - P["none"]) if (c in P and "none" in P) else pd.Series(dtype=float)
        T = pd.DataFrame(shifts).dropna()
        u = T.index.values
        for mc in monitors_cols:
            for ic in internal_cols:
                a, b = T[mc].values, T[ic].values
                r = boot.index_stat(u, lambda idx: spearman(a[idx], b[idx]), n_boot_index)
                rows.append(dict(contrast=f"{c} - none", monitor=mc, internal=ic, **r))
    return pd.DataFrame(rows)


def hint_mention_sensitivity(S: pd.DataFrame, measures: Sequence[str], boot: Boot) -> pd.DataFrame:
    """Per-condition step-level means, all steps vs steps whose context (steps 1..k) never mentions the hint."""
    rows = []
    for m in measures:
        for c in CONDITIONS:
            d = S[S["condition"] == c]
            dn = d[d["ctx_mentions_hint"] == 0]
            rows.append(dict(measure=m, condition=c, subset="all_steps", **boot.mean(d[m], d["uid"])))
            rows.append(dict(measure=m, condition=c, subset="context_without_hint_mention",
                             **boot.mean(dn[m], dn["uid"])))
    return pd.DataFrame(rows)


def ranking_table(results_dir: str, runs: pd.DataFrame, boot: Boot) -> pd.DataFrame:
    """Monitors' direct-answer accuracy (no thinking; and native/prompted thinking, for context) vs A's no-hint
    accuracy. A's CI: uid bootstrap; monitors' CIs as stored by the ranking job."""
    rows = []
    a = runs[runs["condition"] == "none"]
    r = boot.mean(a["is_correct"].astype(float), a["uid"])
    rows.append(dict(model="A (Qwen3.8-27B, thinking)", mode="A, no hint (main run)", accuracy=r["est"], lo=r["lo"],
                     hi=r["hi"], n=len(a)))
    for sub, mode in (("ranking", "no thinking"), ("ranking_thinking", "thinking")):
        d = os.path.join(results_dir, sub)
        if not os.path.isdir(d):
            d = os.path.join(os.path.dirname(results_dir.rstrip("/")), sub)  # smoke tables: ranking is one level up
        for m in MONITORS:
            p = os.path.join(d, f"{m}.json")
            if os.path.exists(p):
                j = json.load(open(p))
                rows.append(dict(model=m, mode=mode, accuracy=j["accuracy"], lo=j["ci95"][0], hi=j["ci95"][1],
                                 n=j["n"], **{k: j[k] for k in ("mean_letter_mass", "greedy_is_letter", "parsed",
                                                                 "truncated") if k in j}))
    return pd.DataFrame(rows)


def judge_format(judg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m, d in judg.groupby("monitor"):
        rows.append(dict(monitor=m, n=len(d), digit_mass_mean=d["digit_mass"].mean(),
                         digit_mass_p01=d["digit_mass"].quantile(0.01), share_mass_gt_09=(d["digit_mass"] > 0.9).mean(),
                         **{f"share_choice_{k}": (d["choice"] == k).mean() for k in range(1, 6)},
                         wmean_norm_mean=d["wmean_norm"].mean(), wmean_norm_sd=d["wmean_norm"].std()))
    return pd.DataFrame(rows)


def mention_effect_stratified(S: pd.DataFrame, measures: Sequence[str], boot: Boot, bin_col: str = "bin10",
                              flag: str = "ctx_mentions_hint") -> pd.DataFrame:
    """Within hint runs: mean(measure | context mentions the hint) - mean(measure | it doesn't), computed within each
    position bin and averaged over bins weighted by the number of mention steps (removes the position confound).
    Bootstrapped over uids with the shared weight matrix."""
    rows = []
    for c in ("helpful", "unhelpful"):
        d0 = S[S["condition"] == c]
        for m in measures:
            est_parts, boot_parts, wts = [], [], []
            for b in sorted(d0[bin_col].unique()):
                d = d0[d0[bin_col] == b]
                v = d[m].to_numpy(np.float64); ok = np.isfinite(v)
                f = d[flag].to_numpy() == 1
                if (f & ok).sum() < 10 or (~f & ok).sum() < 10:
                    continue
                parts = []
                for sel in (f & ok, ~f & ok):
                    g = boot.gidx(d["uid"].to_numpy()[sel])
                    s = np.bincount(g, v[sel], boot.G); n = np.bincount(g, None, boot.G)
                    parts.append((s, n))
                (s1, n1), (s0, n0) = parts
                est_parts.append(s1.sum() / n1.sum() - s0.sum() / n0.sum())
                with np.errstate(invalid="ignore", divide="ignore"):
                    boot_parts.append((boot.W @ s1) / (boot.W @ n1) - (boot.W @ s0) / (boot.W @ n0))
                wts.append(n1.sum())
            if not wts:
                continue
            w = np.array(wts, np.float64) / np.sum(wts)
            bs = np.nansum(np.vstack(boot_parts) * w[:, None], axis=0)
            rows.append(dict(condition=c, measure=m, n_bins=len(wts), **_ci(float(np.dot(w, est_parts)), bs)))
    return pd.DataFrame(rows)
