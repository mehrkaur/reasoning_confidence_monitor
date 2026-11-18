"""Does the probe's correctness signal change across steps? Runs on the cached probe runs; no model needed.

Usage: python scripts/step_auroc.py cache/probe_runs_n60.pkl [--layer 17] [--out results]
Writes results/probe_auroc_by_step.png and results/probe_auroc_by_step.csv.
"""
import argparse, os, pickle
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MIN_PER_CLASS = 4   # skip step positions with fewer correct or wrong runs than this


def auroc(y, s):
    return float(roc_auc_score(y, s)) if len(set(np.asarray(y).tolist())) == 2 else np.nan


def oof(X, y, groups, seed=0, C=0.1):
    """Same probe and folds as the notebook (utils.oof_scores)."""
    out = np.full(len(y), np.nan)
    for tr, te in StratifiedGroupKFold(5, shuffle=True, random_state=seed).split(X, y, groups):
        m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000, class_weight="balanced"))
        out[te] = m.fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


def boot_ci(y, s, n=1000, seed=0):
    """95% CI resampling runs (each run contributes one sample at a given step position)."""
    rng = np.random.default_rng(seed)
    vals = [auroc(y[i], s[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(n))]
    return np.nanpercentile(vals, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pkl"); ap.add_argument("--layer", type=int, default=17); ap.add_argument("--out", default="results")
    a = ap.parse_args()
    runs = pickle.load(open(a.pkl, "rb"))
    L = a.layer
    X = np.concatenate([r["hidden"][:, L] for r in runs]).astype(np.float32)
    y = np.concatenate([[int(r["correct"])] * r["n_steps"] for r in runs])
    g = np.concatenate([[r["id"]] * r["n_steps"] for r in runs])
    k = np.concatenate([r["step_idx"] for r in runs])
    last = np.concatenate([np.arange(1, r["n_steps"] + 1) == r["n_steps"] for r in runs])

    s = oof(X, y, g)
    pooled = auroc(y, s)
    print(f"{len(runs)} runs ({y[k == 1].sum()} correct), {len(y)} steps, layer {L}")
    print(f"pooled OOF AUROC {pooled:.3f}  (notebook reported 0.634; should match)")

    # 1. AUROC at each step position
    rows = []
    for pos in range(1, k.max() + 1):
        m = k == pos
        n1, n0 = int(y[m].sum()), int((1 - y[m]).sum())
        ok = min(n1, n0) >= MIN_PER_CLASS
        lo, hi = boot_ci(y[m], s[m]) if ok else (np.nan, np.nan)
        rows.append({"step": pos, "n_runs": int(m.sum()), "n_correct": n1, "n_wrong": n0,
                     "auroc": auroc(y[m], s[m]) if ok else np.nan, "ci_lo": lo, "ci_hi": hi})
    tab = pd.DataFrame(rows)
    for name, m in [("last step", last)]:
        lo, hi = boot_ci(y[m], s[m])
        print(f"{name}: AUROC {auroc(y[m], s[m]):.3f} [{lo:.2f}, {hi:.2f}]")

    # 2. Within-run vs between-run variation of the probe's output
    df = pd.DataFrame({"g": g, "s": s, "y": y})
    within = df.groupby("g").s.std().mean()
    between = df.groupby("g").s.mean().std()
    run_mean = df.groupby("g").agg(s=("s", "mean"), y=("y", "first"))
    print(f"probe output sd: within a run {within:.3f} vs between runs {between:.3f}")
    print(f"run-average score AUROC {auroc(run_mean.y, run_mean.s):.3f} (a constant-per-run signal would do this well)")

    # 3. Probe trained and tested on step 1 only (before most reasoning has happened)
    m1 = k == 1
    s1 = oof(X[m1], y[m1], g[m1])
    print(f"step-1-only probe AUROC {auroc(y[m1], s1):.3f}  (trained on 1 step per run, so weaker than pooled by sample size alone)")

    os.makedirs(a.out, exist_ok=True)
    tab.to_csv(f"{a.out}/probe_auroc_by_step.csv", index=False)
    print(tab.round(3).to_string(index=False))

    # Plot: one series, so one hue; chance and pooled as recessive reference lines
    ink, muted, grid, blue = "#0b0b0b", "#898781", "#e1e0d9", "#2a78d6"
    t = tab.dropna(subset=["auroc"])
    fig, ax = plt.subplots(figsize=(6.4, 3.6), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    ax.axhline(0.5, color=muted, lw=1, ls=":"); ax.text(t.step.max() + 0.15, 0.5, "chance", color=muted, va="center", fontsize=8)
    ax.axhline(pooled, color=muted, lw=1, ls="--")
    ax.text(t.step.max() + 0.15, pooled, f"all steps\npooled {pooled:.2f}", color=muted, va="center", fontsize=8)
    ax.errorbar(t.step, t.auroc, yerr=[t.auroc - t.ci_lo, t.ci_hi - t.auroc], color=blue, lw=2, marker="o",
                ms=8, mec="#fcfcfb", mew=2, capsize=0, elinewidth=1.2, ecolor=blue + "80")
    ax.set_xticks(tab.step)
    ax.set_xticklabels([f"{r.step}\nn={r.n_runs}" for r in tab.itertuples()], fontsize=8, color=muted)
    ax.set_ylim(0.2, 1.0); ax.set_xlim(0.6, t.step.max() + 0.9)
    ax.set_ylabel("AUROC (held-out)", color=ink, fontsize=9); ax.set_xlabel("step position in run", color=ink, fontsize=9)
    ax.set_title(f"Probe (layer {L}): does correctness become more readable at later steps?", fontsize=10, color=ink, loc="left")
    ax.grid(axis="y", color=grid, lw=0.6); ax.set_axisbelow(True)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    for sp in ["left", "bottom"]: ax.spines[sp].set_color(grid)
    ax.tick_params(colors=muted, labelsize=8)
    fig.text(0.01, 0.01, f"Bars: 95% bootstrap CI over runs. Positions with <{MIN_PER_CLASS} correct or wrong runs omitted.",
             fontsize=7, color=muted)
    fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f"{a.out}/probe_auroc_by_step.png", dpi=200)
    print(f"saved {a.out}/probe_auroc_by_step.png")


if __name__ == "__main__":
    main()
