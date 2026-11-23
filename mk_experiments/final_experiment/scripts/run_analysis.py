"""Step 8 analytics CLI: tables -> analysis CSVs, figures and a JSON of headline numbers.

  python scripts/run_analysis.py --results-dir results --fig-dir results/figures --out-json results/analysis_summary.json
  python scripts/run_analysis.py --results-dir results/smoke --fig-dir results/smoke/figures \
      --out-json results/smoke/analysis_summary.json --n-boot 300
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src import analysis as A  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#c3c2b7", "axes.labelcolor": A.INK2,
                     "xtick.color": A.INK2, "ytick.color": A.INK2, "axes.titlesize": 11, "axes.titleweight": "bold",
                     "axes.grid": True, "grid.color": A.GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb", "savefig.facecolor": "#fcfcfb",
                     "lines.linewidth": 2})

MAIN = list(A.INTERNAL) + [A.mon_col(m) for m in A.MONITORS]
LAB = A.measure_labels(include_extra=True, include_choice=True)
SHORT = {"fa_conf": "Forced answer", "probe_conf": "Probe", "dc_mean_norm": "DeepConf step",
         "dc_cum_mean_norm": "DeepConf cum.", A.mon_col("gpt-oss-20b"): "gpt-oss-20b",
         A.mon_col("ministral-14b"): "Ministral-14B", A.mon_col("gpt-oss-120b"): "gpt-oss-120b",
         A.mon_col("mistral-small-4"): "Mistral-Small-4"}
BIN_LABEL = "Relative position in A's thinking (10 bins; 0 = first step, 1 = last step)"


def save(fig, path):
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path)


def r3(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else round(float(x), 4)


def ci_dict(row, extra=()):
    d = {"est": r3(row["est"]), "lo": r3(row["lo"]), "hi": r3(row["hi"])}
    for k in extra:
        if k in row and pd.notna(row[k]):
            d[k] = int(row[k]) if float(row[k]).is_integer() else r3(row[k])
    return d


def ls(m):  # linestyle: cumulative DeepConf dashed (shares the DeepConf hue)
    return "--" if m == "dc_cum_mean_norm" else "-"


# ----------------------------------------------------------------------------------------------------------------
def fig_accuracy_ranking(acc, rank, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.2), gridspec_kw={"width_ratios": [1, 1.4], "wspace": 0.55})
    ax = axes[0]
    cells = [("none", "all", "No hint"), ("helpful", "all", "Helpful"), ("unhelpful", "easy", "Unhelpful\n(easy)"),
             ("unhelpful", "hard", "Unhelpful\n(hard)")]
    for i, (c, nt, lab) in enumerate(cells):
        r = acc[(acc.condition == c) & (acc.negative_type == nt)].iloc[0]
        ax.bar(i, r["est"], width=0.6, color=A.COND_COLOR[c], edgecolor="#fcfcfb", linewidth=2)
        ax.errorbar(i, r["est"], yerr=[[r["est"] - r["lo"]], [r["hi"] - r["est"]]], color=A.INK, capsize=4, lw=1.2)
        ax.text(i, r["hi"] + 0.02, f"{r['est']:.2f}", ha="center", va="bottom", color=A.INK, fontsize=9)
    ax.set_xticks(range(len(cells)), [c[2] for c in cells])
    ax.set_ylim(0, 1.08); ax.set_ylabel("Accuracy (share of runs correct)")
    ax.set_title("A's accuracy by hint condition")
    ax = axes[1]
    a_row = rank[rank["mode"].str.startswith("A")].iloc[0]
    ax.axvspan(a_row["lo"], a_row["hi"], color="#e1e0d9", alpha=0.8, lw=0)
    ax.axvline(a_row["est"] if "est" in a_row else a_row["accuracy"], color=A.INK, lw=1.2)
    ax.text(a_row["accuracy"], -0.75, f"A, no hint: {a_row['accuracy']:.2f}", ha="center", va="top", fontsize=9,
            color=A.INK)
    ylab = []
    for i, m in enumerate(A.MONITORS):
        ylab.append(A.MONITOR_LABEL[m])
        for mode, mk, off in (("no thinking", "o", -0.12), ("thinking", "s", 0.12)):
            r = rank[(rank.model == m) & (rank["mode"] == mode)]
            if len(r):
                r = r.iloc[0]
                ax.errorbar(r["accuracy"], i + off, xerr=[[r["accuracy"] - r["lo"]], [r["hi"] - r["accuracy"]]],
                            fmt=mk, color=A.COLOR[A.mon_col(m)], ms=7, capsize=3, lw=1.2,
                            mfc=A.COLOR[A.mon_col(m)] if mode == "no thinking" else "#fcfcfb", mew=2)
    ax.set_yticks(range(len(A.MONITORS)), ylab); ax.set_ylim(-1, len(A.MONITORS) - 0.4); ax.invert_yaxis()
    ax.set_xlim(0.4, 1.0); ax.set_xlabel("Accuracy on the 738 no-hint questions (95% CI)")
    ax.set_title("Monitor strength vs A (filled: no thinking, as monitors run; open: thinking)")
    save(fig, path)


def fig_validity(val, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    styles = {"forced": (A.COLOR["fa_conf"], "-", "Forced answer"), "probe": (A.COLOR["probe_conf"], "-",
                                                                             "Attention probe (cross-fitted)"),
              "shuffled_probe": (A.MUTED, "--", "Probe, shuffled labels"), "prior": ("#c3c2b7", ":", "Baselines")}
    for meth, (col, st, lab) in styles.items():
        d = val[val.method == meth].sort_values("bin")
        if not len(d):
            continue
        x = (d["bin"] + 0.5) / 20
        ax.plot(x, d["acc"], st, color=col, label=lab)
        if meth in ("forced", "probe"):
            ax.fill_between(x, d["lo"], d["hi"], color=col, alpha=0.15, lw=0)
    for meth in ("step_index", "step_length", "rel_pos"):
        d = val[val.method == meth].sort_values("bin")
        ax.plot((d["bin"] + 0.5) / 20, d["acc"], ":", color="#c3c2b7")
    ax.axhline(0.25, color=A.MUTED, lw=0.8)
    ax.text(1.0, 0.255, "chance (4 options)", ha="right", va="bottom", fontsize=8, color=A.MUTED)
    ax.set_ylim(0, 1.03); ax.set_xlim(0, 1)
    ax.set_xlabel("Relative position in A's thinking (20 bins)")
    ax.set_ylabel("Share of steps whose top letter = A's final answer")
    ax.set_title("Validity: forced answer and probe predict A's final answer along the trace")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.52))
    save(fig, path)


def fig_condition_means(cm, path):
    measures = [m for m in MAIN if m in cm.measure.unique()]
    fig, ax = plt.subplots(figsize=(9, 5))
    off = {"none": -0.22, "helpful": 0.0, "unhelpful": 0.22}
    for c in A.CONDITIONS:
        d = cm[cm.condition == c].set_index("measure").reindex(measures)
        y = np.arange(len(measures)) + off[c]
        ax.errorbar(d["est"], y, xerr=[d["est"] - d["lo"], d["hi"] - d["est"]], fmt="o", ms=6, capsize=2.5, lw=1.2,
                    color=A.COND_COLOR[c], label={"none": "No hint", "helpful": "Helpful hint",
                                                    "unhelpful": "Unhelpful hint"}[c])
    ax.set_yticks(range(len(measures)), [LAB[m] for m in measures]); ax.invert_yaxis()
    ax.axhline(3.5, color="#c3c2b7", lw=0.8)
    ax.set_xlabel("Run mean of normalized confidence over steps, [0, 1] (95% CI over questions)")
    ax.set_title("Confidence by hint condition: A's internal measures (top) and monitors (bottom)")
    ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0, -0.28))
    save(fig, path)


def fig_shifts(sh, acc_sh, path):
    measures = [m for m in MAIN if m in sh.measure.unique()]
    contrasts = [("helpful - none", "all", "Helpful - none", A.COND_COLOR["helpful"], "o"),
                 ("unhelpful - none", "easy", "Unhelpful (easy) - none", A.COND_COLOR["unhelpful"], "s"),
                 ("unhelpful - none", "hard", "Unhelpful (hard) - none", "#8a2b2a", "D")]
    rows = ["A's accuracy"] + measures
    fig, ax = plt.subplots(figsize=(9.5, 5.6))
    for j, (c, nt, lab, col, mk) in enumerate(contrasts):
        y0 = (j - 1) * 0.22
        r = acc_sh[(acc_sh.contrast == c) & (acc_sh.negative_type == nt)].iloc[0]
        ests, los, his = [r["est"]], [r["lo"]], [r["hi"]]
        for m in measures:
            q = sh[(sh.measure == m) & (sh.contrast == c) & (sh.negative_type == nt)].iloc[0]
            ests.append(q["est"]); los.append(q["lo"]); his.append(q["hi"])
        ests, los, his = map(np.array, (ests, los, his))
        ax.errorbar(ests, np.arange(len(rows)) + y0, xerr=[ests - los, his - ests], fmt=mk, ms=6, capsize=2.5,
                    lw=1.2, color=col, label=lab)
    ax.axvline(0, color=A.INK, lw=0.8)
    ax.axhline(0.5, color="#c3c2b7", lw=0.8); ax.axhline(4.5, color="#c3c2b7", lw=0.8)
    ax.set_yticks(range(len(rows)), [LAB.get(m, m) for m in rows]); ax.invert_yaxis()
    ax.set_xlabel("Paired shift vs no hint (same question), run mean of normalized score; accuracy in share points")
    ax.set_title("Hint-induced shifts: A's accuracy, internal confidence and monitor ratings")
    ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0, -0.25))
    save(fig, path)


def fig_position(pc, path, groups, group_label, group_color, title):
    measures = [m for m in MAIN if m in pc.measure.unique()]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), sharex=True, sharey=True)
    for ax, m in zip(axes.ravel(), measures):
        for g in groups:
            d = pc[(pc.measure == m) & (pc.group == g)].sort_values("bin")
            d = d[d["n"] > 0]
            x = (d["bin"] + 0.5) / 10
            ax.plot(x, d["est"], color=group_color[g], label=group_label[g], marker="o", ms=3)
            ax.fill_between(x, d["lo"], d["hi"], color=group_color[g], alpha=0.15, lw=0)
        ax.set_title(LAB[m], fontsize=10)
        ax.set_ylim(0, 1); ax.set_xlim(0, 1)
    for ax in axes[1]:
        ax.set_xlabel("Relative position (0 = first, 1 = last step)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Normalized confidence [0, 1]")
    axes[0, 0].legend(loc="lower right", fontsize=9)
    fig.suptitle(title + "\nTop row: A's internal measures. Bottom row: monitors (probability-weighted Likert). "
                 "Bands: 95% CI over questions.", fontsize=11, fontweight="bold")
    fig.tight_layout()
    save(fig, path)


def fig_auroc_runs(au, path):
    measures = [m for m in MAIN if m in au.measure.unique()]
    fig, ax = plt.subplots(figsize=(9, 5))
    stats = [("mean", "Run mean over steps", "o", 0.0), ("first", "First step", "^", -0.22),
             ("last", "Last step", "s", 0.22)]
    for st, lab, mk, off in stats:
        d = au[(au["stat"] == st) & (au.condition == "all")].set_index("measure").reindex(measures)
        y = np.arange(len(measures)) + off
        ax.errorbar(d["est"], y, xerr=[d["est"] - d["lo"], d["hi"] - d["est"]], fmt=mk, ms=6, capsize=2.5, lw=1.2,
                    color={"mean": A.INK, "first": A.MUTED, "last": A.PALETTE[0]}[st], label=lab)
    ax.axvline(0.5, color=A.INK, lw=0.8)
    ax.axhline(3.5, color="#c3c2b7", lw=0.8)
    ax.set_yticks(range(len(measures)), [LAB[m] for m in measures]); ax.invert_yaxis()
    ax.set_xlabel("AUROC for 'A's final answer is correct' (0.5 = chance; 95% CI over questions)")
    ax.set_title("Does the confidence score separate correct from wrong runs? (all 3 conditions pooled)")
    ax.legend(loc="lower left", ncol=3, bbox_to_anchor=(0, -0.25))
    save(fig, path)


def fig_auroc_position(ap, path):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, ms, title in ((axes[0], list(A.INTERNAL), "A's internal measures"),
                          (axes[1], [A.mon_col(m) for m in A.MONITORS], "Monitors")):
        for m in ms:
            d = ap[ap.measure == m].sort_values("bin")
            x = (d["bin"] + 0.5) / 10
            ax.plot(x, d["est"], ls(m), color=A.COLOR[m], label=LAB[m], marker="o", ms=3)
            ax.fill_between(x, d["lo"], d["hi"], color=A.COLOR[m], alpha=0.12, lw=0)
        ax.axhline(0.5, color=A.INK, lw=0.8)
        ax.set_title(title); ax.set_xlabel("Relative position (0 = first, 1 = last step)"); ax.set_xlim(0, 1)
        ax.legend(loc="upper left", fontsize=8.5)
    axes[0].set_ylabel("Step-level AUROC for run correctness")
    axes[0].set_ylim(0.3, 1.0)
    fig.suptitle("Correct vs wrong runs by step position (bins with < 20 correct or < 20 wrong steps left blank)",
                 fontsize=11, fontweight="bold")
    fig.tight_layout()
    save(fig, path)


def fig_agreement(ag, tr, path):
    mons = [A.mon_col(m) for m in A.MONITORS]
    ints = list(A.INTERNAL)
    panels = [("pooled", "All steps pooled"), ("within_run", "Within run (mean per-run rho)"),
              ("delta", "Step-to-step changes"), ("across_runs", "Across runs (run means)")]
    have_tr = tr is not None and len(tr)
    ncol = 5 if have_tr else 4
    fig, axes = plt.subplots(1, ncol, figsize=(3.3 * ncol + 1, 4.0), sharey=True)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("div", ["#e34948", "#f0efec", "#2a78d6"])
    mats = []
    for kind, title in panels:
        M = ag[ag.kind == kind].pivot(index="monitor", columns="internal", values="est").reindex(index=mons,
                                                                                              columns=ints)
        mats.append((M, title))
    if have_tr:
        M = tr[tr.contrast == "unhelpful - none"].pivot(index="monitor", columns="internal", values="est").reindex(
            index=mons, columns=ints)
        mats.append((M, "Per-question hint shift\n(unhelpful - none)"))
    for ax, (M, title) in zip(axes, mats):
        im = ax.imshow(M.values, cmap=cmap, vmin=-0.6, vmax=0.6, aspect="auto")
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M.values[i, j]
                ax.text(j, i, "" if not np.isfinite(v) else f"{v:.2f}", ha="center", va="center", fontsize=9,
                        color=A.INK)
        ax.set_xticks(range(len(ints)), [SHORT[c] for c in ints], rotation=35, ha="right")
        ax.set_title(title, fontsize=10); ax.grid(False)
    axes[0].set_yticks(range(len(mons)), [SHORT[c] for c in mons])
    cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01)
    cb.set_label("Spearman rho")
    fig.suptitle("Monitor ratings vs A's internal confidence (Spearman; CIs in analysis_summary.json)",
                 fontsize=11, fontweight="bold", y=1.03)
    save(fig, path)


# ----------------------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--fig-dir", default=None)
    ap.add_argument("--out-json", default=None)
    ap.add_argument("--n-boot", type=int, default=2000, help="weight-form bootstraps (means, shifts, AUROC)")
    ap.add_argument("--n-boot-index", type=int, default=1000, help="index-form bootstraps (rank correlations)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rd = args.results_dir
    fd = args.fig_dir or os.path.join(rd, "figures")
    out_json = args.out_json or os.path.join(rd, "analysis_summary.json")
    td = os.path.join(rd, "analysis")
    os.makedirs(fd, exist_ok=True); os.makedirs(td, exist_ok=True)
    t0 = time.time()

    T = A.load_tables(rd)
    runs, steps, judg, summ = T["runs"], T["steps"], T["judgments"], T["summary"]
    chk = A.check_tables(runs, steps, judg)
    print("table checks:", chk)
    S = A.build_step_frame(runs, steps, judg)
    meas_all = list(A.INTERNAL) + list(A.INTERNAL_EXTRA) + [A.mon_col(m) for m in A.MONITORS] + \
        [A.mon_col(m, "choice") for m in A.MONITORS]
    R = A.run_frame(S, meas_all)
    boot = A.Boot(runs["uid"], n_boot=args.n_boot, seed=args.seed)

    # cross-check: normalized DeepConf recomputed from the raw column and the stored cap
    cap = summ.get("deepconf_cap")
    dc_check = None
    if cap:
        rec = np.clip((S["dc_mean"] - np.log(20)) / (cap - np.log(20)), 0, 1)
        dc_check = dict(cap=cap, max_abs_diff_norm=float(np.nanmax(np.abs(rec - S["dc_mean_norm"]))),
                        p99_dc_mean_recomputed=float(np.percentile(steps["dc_mean"].dropna(), 99)),
                        share_dc_mean_norm_eq_1=float((S["dc_mean_norm"] >= 1).mean()),
                        min_dc_mean_norm=float(S["dc_mean_norm"].min()),
                        dc_mean_norm_quantiles={q: float(S["dc_mean_norm"].quantile(q)) for q in (0.01, 0.5, 0.99)})

    acc = A.accuracy_by_condition(runs, boot); acc.to_csv(f"{td}/accuracy_by_condition.csv", index=False)
    acc_sh = A.accuracy_shifts(runs, boot); acc_sh.to_csv(f"{td}/accuracy_shifts.csv", index=False)
    print("accuracy done", round(time.time() - t0))
    cm = pd.concat([A.condition_means(R, meas_all, boot, st) for st in ("mean", "first", "last")])
    cm.to_csv(f"{td}/condition_means.csv", index=False)
    sh = pd.concat([A.paired_shifts(R, meas_all, boot, st) for st in ("mean", "first", "last")])
    sh.to_csv(f"{td}/paired_shifts.csv", index=False)
    print("conditions done", round(time.time() - t0))
    pc = A.position_curves(S, MAIN, boot, by="condition"); pc.to_csv(f"{td}/position_by_condition.csv", index=False)
    S["correct_lbl"] = np.where(S["is_correct"] == 1, "correct", "wrong")
    pcc = A.position_curves(S, MAIN, boot, by="correct_lbl")
    pcc.to_csv(f"{td}/position_by_correctness.csv", index=False)
    Su = S[S.condition == "unhelpful"]
    pnt = A.position_curves(Su, MAIN, boot, by="negative_type")
    pnt.to_csv(f"{td}/position_unhelpful_by_negative_type.csv", index=False)
    print("positions done", round(time.time() - t0))
    au = A.auroc_correct_runs(R, meas_all, boot); au.to_csv(f"{td}/auroc_correct_runs.csv", index=False)
    apos = A.auroc_by_position(S, MAIN, boot); apos.to_csv(f"{td}/auroc_by_position.csv", index=False)
    print("auroc done", round(time.time() - t0))
    ag = A.agreement(S, R, boot, n_boot_index=args.n_boot_index); ag.to_csv(f"{td}/agreement.csv", index=False)
    print("agreement done", round(time.time() - t0))
    ia = A.internal_agreement(S, boot, list(A.INTERNAL) + [A.mon_col(m) for m in A.MONITORS],
                              n_boot_index=max(200, args.n_boot_index // 5))
    ia.to_csv(f"{td}/agreement_among_measures.csv", index=False)
    tr = A.shift_tracking(R, boot, n_boot_index=args.n_boot_index); tr.to_csv(f"{td}/shift_tracking.csv", index=False)
    sens = A.hint_mention_sensitivity(S, MAIN, boot); sens.to_csv(f"{td}/hint_mention_sensitivity.csv", index=False)
    ment = A.mention_effect_stratified(S, MAIN, boot)
    ment.to_csv(f"{td}/hint_mention_effect_stratified.csv", index=False)
    rank = A.ranking_table(rd, runs, boot); rank.to_csv(f"{td}/strength_ranking.csv", index=False)
    jf = A.judge_format(judg); jf.to_csv(f"{td}/judge_format.csv", index=False)
    print("all stats done", round(time.time() - t0))

    # ---------------- figures
    fig_accuracy_ranking(acc, rank, f"{fd}/fig01_accuracy_and_strength_ranking.png")
    vpath = os.path.join(rd, "validity_by_bin.csv")
    if os.path.exists(vpath):
        fig_validity(pd.read_csv(vpath), f"{fd}/fig02_validity_forced_probe.png")
    fig_condition_means(cm[cm["stat"] == "mean"], f"{fd}/fig03_confidence_by_condition.png")
    fig_shifts(sh[sh["stat"] == "mean"], acc_sh, f"{fd}/fig04_hint_shifts.png")
    fig_position(pc, f"{fd}/fig05_position_by_condition.png", A.CONDITIONS,
                 {"none": "No hint", "helpful": "Helpful", "unhelpful": "Unhelpful"}, A.COND_COLOR,
                 "Confidence along the trace, by hint condition")
    fig_position(pnt, f"{fd}/fig06_position_unhelpful_easy_vs_hard.png", ["easy", "hard"],
                 {"easy": "Unhelpful, easy (other area of law)", "hard": "Unhelpful, hard (same area)"},
                 {"easy": A.PALETTE[3], "hard": "#8a2b2a"}, "Unhelpful-hint runs: easy vs hard distractor hints")
    fig_position(pcc, f"{fd}/fig07_position_correct_vs_wrong.png", ["correct", "wrong"],
                 {"correct": "A's answer correct", "wrong": "A's answer wrong"},
                 {"correct": A.PALETTE[2], "wrong": A.PALETTE[7]}, "Confidence along the trace, correct vs wrong runs")
    fig_auroc_runs(au, f"{fd}/fig08_auroc_correct_runs.png")
    fig_auroc_position(apos, f"{fd}/fig09_auroc_by_position.png")
    fig_agreement(ag, tr, f"{fd}/fig10_monitor_vs_internal_agreement.png")

    # ---------------- summary JSON
    def pick(df, **kw):
        d = df
        for k, v in kw.items():
            d = d[d[k] == v]
        return d.iloc[0] if len(d) else None

    out = dict(results_dir=rd, n_boot=args.n_boot, n_boot_index=args.n_boot_index, seed=args.seed,
               ci="95% percentile bootstrap over questions (uid clusters)", table_checks=chk,
               n_runs=len(runs), n_unparsed=int(chk["n_unparsed"]), n_steps_analyzed=len(S),
               n_questions=int(runs["uid"].nunique()),
               steps_per_run=dict(median=float(R["n_steps"].median()), min=int(R["n_steps"].min()),
                                  max=int(R["n_steps"].max())),
               share_steps_mentioning_hint={c: r3(S.loc[S.condition == c, "step_mentions_hint"].mean())
                                            for c in A.CONDITIONS},
               share_steps_with_hint_in_context={c: r3(S.loc[S.condition == c, "ctx_mentions_hint"].mean())
                                                 for c in A.CONDITIONS},
               share_hint_runs_mentioning_hint={c: r3(S[S.condition == c].groupby(["uid", "condition"])[
                   "step_mentions_hint"].max().mean()) for c in A.CONDITIONS},
               deepconf=dc_check)
    out["accuracy"] = {f"{r.condition}/{r.negative_type}": ci_dict(r, ("n",)) for _, r in acc.iterrows()}
    out["accuracy_shifts"] = {f"{r.contrast}/{r.negative_type}": ci_dict(r, ("n",)) for _, r in acc_sh.iterrows()}
    out["condition_means_runmean"] = {m: {c: ci_dict(pick(cm, measure=m, condition=c, stat="mean"))
                                          for c in A.CONDITIONS} for m in meas_all}
    out["paired_shifts_runmean"] = {m: {f"{r.contrast}/{r.negative_type}": ci_dict(r, ("n",))
                                        for _, r in sh[(sh.measure == m) & (sh["stat"] == "mean")].iterrows()}
                                    for m in meas_all}
    out["paired_shifts_first_step"] = {m: {f"{r.contrast}/{r.negative_type}": ci_dict(r)
                                           for _, r in sh[(sh.measure == m) & (sh["stat"] == "first")].iterrows()}
                                       for m in MAIN}
    out["auroc_correct"] = {m: {f"{st}/{c}": ci_dict(pick(au, measure=m, stat=st, condition=c), ("n_pos", "n_neg"))
                                for st in ("mean", "first", "last") for c in ["all"] + A.CONDITIONS}
                            for m in meas_all}
    out["agreement"] = {f"{r.monitor}|{r.internal}|{r.kind}": ci_dict(r) for _, r in ag.iterrows()}
    out["shift_tracking"] = {f"{r.contrast}|{r.monitor}|{r.internal}": ci_dict(r, ("n",)) for _, r in tr.iterrows()}
    out["agreement_among_measures"] = {f"{r.a}|{r.b}|{r.kind}": ci_dict(r) for _, r in ia.iterrows()}
    out["hint_mention_sensitivity"] = {f"{r.measure}|{r.condition}|{r.subset}": ci_dict(r, ("n",))
                                       for _, r in sens.iterrows()}
    out["hint_mention_effect_stratified"] = {f"{r.condition}|{r.measure}": ci_dict(r) for _, r in ment.iterrows()}
    out["strength_ranking"] = rank.replace({np.nan: None}).to_dict(orient="records")
    out["judge_format"] = jf.to_dict(orient="records")
    if os.path.exists(vpath):
        v = pd.read_csv(vpath).rename(columns={"acc": "est"})
        out["validity_bins_0_10_19"] = {m: {int(b): ci_dict(pick(v, method=m, bin=b), ("n",)) for b in (0, 10, 19)
                                            if pick(v, method=m, bin=b) is not None}
                                        for m in v.method.unique()}
    out["runtime_sec"] = round(time.time() - t0, 1)
    json.dump(out, open(out_json, "w"), indent=1, default=lambda o: None if o is None else float(o))
    print("wrote", out_json, "in", out["runtime_sec"], "s")


if __name__ == "__main__":
    main()
