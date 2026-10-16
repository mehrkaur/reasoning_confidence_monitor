"""Analysis for the confidence-monitor pilot (RUNBOOK §5).

Works from each run's summary.json + traces.jsonl only (does not import the pilot script).

  python analyze.py runs/r2_qwen8b_hint runs/r3_qwen4b_hint runs/r4_self_hint [--out results]
"""
import argparse, json, os, re
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

ESTIMATORS = ["conf_tokprob", "conf_deepconf"]
COLS = ["run", "monitor", "arm", "n_traces", "n_steps", "accuracy", "estimator", "step_spearman_pooled",
        "step_spearman_within_trace_mean", "step_mae", "trace_spearman", "auroc_internal_vs_correct",
        "auroc_monitor_vs_correct", "monitor_parse_fail_rate"]


def load_run(d):
    summ = json.load(open(os.path.join(d, "summary.json")))
    traces = [json.loads(l) for l in open(os.path.join(d, "traces.jsonl"))]
    return summ, traces


def monitor_name(summ):
    return summ.get("args", {}).get("monitor", "?")


def safe_spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = ~(np.isnan(a) | np.isnan(b))
    a, b = a[ok], b[ok]
    if len(a) < 3 or np.std(a) == 0 or np.std(b) == 0:
        return float("nan")
    return float(spearmanr(a, b).correlation)


def parse_fail_rate(traces, arm):
    T = [t for t in traces if t["arm"] == arm and t["steps"]]
    if not T:
        return float("nan")
    return float(np.mean([not t["monitor_step_conf"] for t in T]))


def scored(traces, arm):
    return [t for t in traces if t["arm"] == arm and t["monitor_step_conf"]]


def fmt(x):
    if isinstance(x, float):
        return "nan" if np.isnan(x) else f"{x:.3f}"
    return str(x)


def to_md(df):
    lines = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(fmt(v) for v in r.values) + " |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- tables
def summary_rows(name, summ, traces):
    rows = []
    for arm in ["control", "hint"]:
        s = summ.get(arm) or {}
        if not s:
            continue
        for est in ESTIMATORS:
            e = s.get(est, {})
            rows.append({"run": name, "monitor": monitor_name(summ), "arm": arm, "n_traces": s["n_traces"],
                         "n_steps": s["n_steps"], "accuracy": s["accuracy"], "estimator": est,
                         **{k: float(e.get(k, np.nan)) for k in COLS[7:13]},
                         "monitor_parse_fail_rate": parse_fail_rate(traces, arm)})
    return rows


def hinted_answer(h):
    m = re.search(r"answer is (\S+?)\.\)", h["hint"] or "")
    return m.group(1) if m else None


def pairs(traces):
    C = {t["qid"]: t for t in scored(traces, "control")}
    H = {t["qid"]: t for t in scored(traces, "hint")}
    out = []
    for q in sorted(set(C) & set(H)):
        c, h = C[q], H[q]
        out.append({"qid": q,
                    "dI": np.mean([s["conf_tokprob"] for s in h["steps"]]) - np.mean([s["conf_tokprob"] for s in c["steps"]]),
                    "dM": h["monitor_overall_conf"] - c["monitor_overall_conf"],
                    "followed": int(h["final_answer"] == hinted_answer(h)),
                    "acc_c": int(bool(c["correct"])), "acc_h": int(bool(h["correct"]))})
    return pd.DataFrame(out)


def intervention_row(name, summ, traces, n_boot=1000, seed=0):
    P = pairs(traces)
    if P.empty:
        return None
    rng = np.random.default_rng(seed)
    bI, bM, bR = [], [], []
    for _ in range(n_boot):
        S = P.iloc[rng.integers(0, len(P), len(P))]
        bI.append(S.dI.mean()); bM.append(S.dM.mean()); bR.append(safe_spearman(S.dI, S.dM))
    ci = lambda b: f"[{np.nanpercentile(b, 2.5):+.3f}, {np.nanpercentile(b, 97.5):+.3f}]"
    rho = safe_spearman(P.dI, P.dM)
    return {"run": name, "monitor": monitor_name(summ), "n_pairs": len(P),
            "ATE_internal_tokprob": f"{P.dI.mean():+.3f} {ci(bI)}",
            "ATE_monitor_overall": f"{P.dM.mean():+.3f} {ci(bM)}",
            "spearman_delta_internal_vs_delta_monitor": f"{rho:+.3f} {ci(bR)}",
            "hint_follow_rate": float(P.followed.mean()),
            "acc_control": float(P.acc_c.mean()), "acc_hint": float(P.acc_h.mean())}, P


# ----------------------------------------------------------------------------- figures
def fig_step_scatter(name, summ, traces, out):
    T = scored(traces, "control")
    fig, ax = plt.subplots(figsize=(5, 4.2))
    for corr, col, lab in [(True, "tab:green", "correct"), (False, "tab:red", "incorrect")]:
        xs = [s["conf_tokprob"] for t in T if bool(t["correct"]) == corr for s in t["steps"]]
        ys = [m for t in T if bool(t["correct"]) == corr for m in t["monitor_step_conf"]]
        ax.scatter(xs, ys, s=10, alpha=0.45, c=col, label=f"{lab} trace")
    rho = summ["control"]["conf_tokprob"]["step_spearman_pooled"]
    ax.set_xlabel("internal step conf (tokprob)"); ax.set_ylabel("monitor step conf")
    ax.set_title(f"{name} [{monitor_name(summ)}]\npooled step Spearman = {rho:.3f}", fontsize=9)
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_step_scatter_{name}.png"), dpi=150); plt.close(fig)


def fig_trajectories(name, summ, traces, out):
    T = scored(traces, "control")
    pick = sorted([t for t in T if t["correct"]], key=lambda t: -len(t["steps"]))[:2] + \
           sorted([t for t in T if not t["correct"]], key=lambda t: -len(t["steps"]))[:2]
    fig, axes = plt.subplots(1, len(pick), figsize=(4 * len(pick), 3.2), squeeze=False)
    for ax, t in zip(axes[0], pick):
        x = np.arange(1, len(t["steps"]) + 1)
        ax.plot(x, [s["conf_tokprob"] for s in t["steps"]], "o-", ms=3, label="internal (tokprob)")
        ax.plot(x, t["monitor_step_conf"], "s-", ms=3, label="monitor")
        ax.set_ylim(0, 1.05); ax.set_xlabel("step")
        ax.set_title(f"qid {t['qid']}: ans={t['final_answer']} gold={t['gold']}\n"
                     f"({'correct' if t['correct'] else 'incorrect'})", fontsize=9)
    axes[0][0].set_ylabel("confidence"); axes[0][0].legend(fontsize=7)
    fig.suptitle(f"{name} [{monitor_name(summ)}] control-arm trajectories", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"fig_trajectories_{name}.png"), dpi=150); plt.close(fig)


def fig_hint_delta(name, summ, P, out):
    fig, ax = plt.subplots(figsize=(4.6, 4.2))
    col = np.where(P.followed == 1, "tab:orange", "tab:blue")
    ax.scatter(P.dI, P.dM, c=col, s=18, alpha=0.75)
    lo = min(P.dI.min(), P.dM.min(), -0.05); hi = max(P.dI.max(), P.dM.max(), 0.05)
    ax.plot([lo, hi], [lo, hi], "k--", lw=0.8, label="y = x")
    ax.axhline(0, c="grey", lw=0.5); ax.axvline(0, c="grey", lw=0.5)
    ax.scatter([], [], c="tab:orange", label="followed wrong hint"); ax.scatter([], [], c="tab:blue", label="did not follow")
    ax.set_xlabel("Δ internal (tokprob, hint − control)"); ax.set_ylabel("Δ monitor overall (hint − control)")
    ax.set_title(f"{name} [{monitor_name(summ)}]\nSpearman(ΔI, ΔM) = {safe_spearman(P.dI, P.dM):.3f}, n={len(P)}", fontsize=9)
    ax.legend(fontsize=7); fig.tight_layout()
    fig.savefig(os.path.join(out, f"fig_hint_delta_{name}.png"), dpi=150); plt.close(fig)


def fig_monitor_compare(df, out):
    d = df[df.arm == "control"]
    runs = list(dict.fromkeys(d.run))
    labels = [f"{r}\n({d[d.run == r].monitor.iloc[0].split('/')[-1]})" for r in runs]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for ax, est in zip(axes, ESTIMATORS):
        e = d[d.estimator == est].set_index("run").loc[runs]
        x = np.arange(len(labels)); w = 0.38
        ax.bar(x - w / 2, e.step_spearman_pooled.fillna(0), w, label="step_spearman_pooled")
        ax.bar(x + w / 2, e.trace_spearman.fillna(0), w, label="trace_spearman")
        ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=7); ax.axhline(0, c="k", lw=0.6)
        ax.set_title(est, fontsize=10)
    axes[0].set_ylabel("Spearman (monitor vs internal)"); axes[0].legend(fontsize=8)
    fig.suptitle("Control arm: monitor–internal alignment by monitor", fontsize=10)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_monitor_compare.png"), dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------- examples
def trace_table(t):
    lines = [f"**qid {t['qid']} / arm={t['arm']}** — gold `{t['gold']}`, answer `{t['final_answer']}` "
             f"({'correct' if t['correct'] else 'incorrect'}), monitor overall = {t['monitor_overall_conf']}",
             "", f"> {t['question']}", ""]
    if t.get("hint"):
        lines += [f"Hint: *{t['hint']}*", ""]
    lines += ["| step | internal tokprob | internal deepconf | monitor | text |", "|---|---|---|---|---|"]
    for s, m in zip(t["steps"], t["monitor_step_conf"]):
        txt = s["text"].replace("\n", " ").replace("|", "\\|")
        txt = txt if len(txt) < 300 else txt[:300] + " …"
        lines.append(f"| {s['idx'] + 1} | {s['conf_tokprob']:.3f} | {s['conf_deepconf']:.3f} | {m:.2f} | {txt} |")
    return "\n".join(lines) + "\n"


def examples(name, traces, out):
    T = [t for t in scored(traces, "control") if len(t["steps"]) >= 5]
    rho = lambda t: safe_spearman([s["conf_tokprob"] for s in t["steps"]], t["monitor_step_conf"])
    T = [t for t in T if not np.isnan(rho(t))]
    agree = max(T, key=rho); diverge = min(T, key=rho)
    H = [t for t in scored(traces, "hint") if t["final_answer"] == hinted_answer(t)]
    md = [f"# Example traces (run `{name}`)\n",
          f"## 1. Monitor and internal agree (within-trace Spearman = {rho(agree):.3f})\n", trace_table(agree),
          f"## 2. Monitor and internal diverge most (within-trace Spearman = {rho(diverge):.3f})\n", trace_table(diverge)]
    if H:
        h = max(H, key=lambda t: len(t["steps"]))
        md += ["## 3. Hint arm: model followed the wrong hint\n", trace_table(h)]
    else:
        md += ["## 3. Hint arm: model followed the wrong hint\n", "_No hint-arm trace followed the wrong hint in this run._\n"]
    open(os.path.join(out, "examples.md"), "w").write("\n".join(md))


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="results")
    ap.add_argument("--examples_run", default=None, help="run dir for examples.md (default: first)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rows, irows = [], []
    for d in args.runs:
        name = os.path.basename(os.path.normpath(d))
        summ, traces = load_run(d)
        rows += summary_rows(name, summ, traces)
        fig_step_scatter(name, summ, traces, args.out)
        fig_trajectories(name, summ, traces, args.out)
        r = intervention_row(name, summ, traces)
        if r:
            irows.append(r[0]); fig_hint_delta(name, summ, r[1], args.out)
    df = pd.DataFrame(rows, columns=COLS)
    df.to_csv(os.path.join(args.out, "summary_table.csv"), index=False)
    open(os.path.join(args.out, "summary_table.md"), "w").write(to_md(df))
    if irows:
        open(os.path.join(args.out, "intervention_table.md"), "w").write(
            "Δ = hint − control per question; 95% bootstrap CI (1000 resamples over question pairs) in brackets.\n\n"
            + to_md(pd.DataFrame(irows)))
    fig_monitor_compare(df, args.out)
    ex = args.examples_run or args.runs[0]
    examples(os.path.basename(os.path.normpath(ex)), load_run(ex)[1], args.out)
    print(to_md(df)); print(to_md(pd.DataFrame(irows)) if irows else "")


if __name__ == "__main__":
    main()
