"""Generates cot_confidence_scaled.ipynb. Run from this folder: python make_nb.py
Based on ../colab_t4/scripts/make_nb.py (the T4 Colab notebook); same experiment, scaled to many GSM8K questions."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s, **meta: C.append(nbf.v4.new_code_cell(s.strip(), metadata=meta))

md(r"""
# Step-wise CoT confidence monitoring: scaled run (DeltaAI, 1× GH200)

Can a monitor model **M** estimate the confidence of a reasoner **A** at each step of A's chain of thought? We compare M's
*perceived* confidence (5-point Likert) with A's *internal* confidence: mean token probability, forced-answer
probability, and a linear probe on A's hidden states.

**What changed from the T4 Colab run (`../colab_t4/cot_confidence_monitoring.ipynb`).**
- **Data.** A answers `N_TRAIN` GSM8K **train** questions (1000 or 2000), and every run is analyzed. The T4 run analyzed
  one hand-written question (the bakery problem) and used 60 GSM8K runs only to train the probe. No new questions are
  written here.
- **Probe output per run.** Every step gets an **out-of-fold** probe score from a probe that never saw that question
  (nested cross-validation, below). This replaces "fit on the training runs, apply to the one analyzed run."
- **Lineup check** on `LINEUP_N` = 250 GSM8K **test** questions instead of 10, with bootstrap CIs.
- **Added analysis** (no extra generation): per-step AUROC of each measure, mean curves for correct vs wrong runs,
  correlations between the measures, probe calibration, and nested CV for an unbiased probe AUROC.
- **Speed only, same quantities:** forced-answer scores and monitor ratings are computed in padded batches; results are
  cached per question so an interrupted job resumes.

**Unchanged:** the models, A's prompt (numbered steps, at most 6), greedy decoding, step splitting, the forced-answer
context and score, the monitor prompt, scale and prefill, and the probe recipe (last content token of each step,
standardised L2 logistic regression with `C=0.1`, class-balanced, grouped stratified 5-fold CV, embeddings excluded).
""")

md("## Section 0: Setup and model lineup check")
code(r"""
import os, sys, time, json, re, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, matplotlib
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
sys.path.insert(0, os.path.abspath("."))
import utils as U
""")
code(r"""
# Parameters. papermill overrides these, e.g. `papermill ... -p N_TRAIN 2000`.
N_TRAIN = 1000        # GSM8K train questions A answers; all are analyzed (1000 or 2000, see RUN_ON_DELTAAI.md)
LINEUP_N = 250        # GSM8K test questions for the model-strength check
A_MODEL = "Qwen/Qwen3-1.7B"
MONITORS = {
    "M_1": "microsoft/Phi-4-mini-instruct",         # stronger, different family (3.8B)
    "M_2": "HuggingFaceTB/SmolLM2-1.7B-Instruct",   # weaker at math, different family
    "M_3": "Qwen/Qwen3-4B",                         # stronger, same family
    "M_4": "Qwen/Qwen3-0.6B",                       # weaker, same family
}
FULL_CONTEXT_ROLES = ["M_1", "M_2"]
SEED = 0
MAX_NEW_TOKENS = 512
GEN_BATCH = 64        # generation batch size
SCORE_BATCH = 32      # forced-answer and monitor forward-pass batch size
CHUNK = 250           # A runs are cached in chunks of this many questions (keep fixed so caches are reused)
N_JOBS = int(os.environ.get("SLURM_CPUS_PER_TASK", os.cpu_count() or 1))   # CPU workers for probe fitting
N_BOOT = 1000         # bootstrap resamples for CIs
DATA_DIR = "data"     # GSM8K JSONL written by setup_env.sh
""", tags=["parameters"])
code(r"""
torch.manual_seed(SEED); np.random.seed(SEED)
CACHE, RESULTS = "cache", "results"
os.environ["PYTHONPATH"] = os.path.abspath(".") + os.pathsep + os.environ.get("PYTHONPATH", "")   # joblib workers import utils
os.makedirs(CACHE, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)
DEVICE = U.device()
TIMES = json.load(open(f"{RESULTS}/timings.json")) if os.path.exists(f"{RESULTS}/timings.json") else {}
def timed(stage, t0):   # wall time per stage of THIS run folder (stages served from cache take ~0s)
    TIMES[stage] = round(time.time() - t0, 1)
    json.dump(TIMES, open(f"{RESULTS}/timings.json", "w"), indent=1)
short = lambda name: name.split("/")[-1]
U.log(f"device {DEVICE} | dtype {U.dtype()} | torch {torch.__version__} | "
      f"{torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no CUDA GPU'} | N_TRAIN {N_TRAIN} | "
      f"LINEUP_N {LINEUP_N} | N_JOBS {N_JOBS} | HF_HUB_OFFLINE={os.environ.get('HF_HUB_OFFLINE')}")
""")
md(r"""
**Lineup check.** Each candidate solves the same `LINEUP_N` GSM8K **test** questions (greedy, the same numbered-step
prompt as A). An ordering is **clear** when the 95% bootstrap CI of the accuracy difference vs A (paired over questions)
excludes 0.
""")
code(r"""
t0 = time.time()
lineup_path = f"{CACHE}/lineup_n{LINEUP_N}.pkl"
lineup = U.cache_load(lineup_path) or {}
test_probs = U.load_gsm8k("test", LINEUP_N, SEED, DATA_DIR)
for role, name in [("A", A_MODEL)] + list(MONITORS.items()):
    if name in lineup: continue
    t = time.time(); U.log(f"lineup: {role} {name}")
    model, tok = U.load_model(name)
    outs = U.generate_batch(model, tok, name, [U.A_PROMPT.format(q=p["question"]) for p in test_probs], MAX_NEW_TOKENS, GEN_BATCH)
    preds = [U.extract_answer(o) for o in outs]
    correct = np.array([U.num_eq(a, p["gold"]) for a, p in zip(preds, test_probs)])
    lineup[name] = {"params_B": U.n_params(model) / 1e9, "acc": float(correct.mean()), "correct": correct,
                    "preds": preds, "outputs": outs, "sec": time.time() - t}
    del model, tok; U.free(); U.cache_save(lineup, lineup_path)
    U.log(f"  {role} acc {lineup[name]['acc']:.3f} ({lineup[name]['sec']:.0f}s)")

rng = np.random.default_rng(SEED)
boot_idx = rng.integers(0, LINEUP_N, (N_BOOT, LINEUP_N))
a_corr = np.asarray(lineup[A_MODEL]["correct"], float)
intended = {"M_1": ">", "M_2": "<", "M_3": ">", "M_4": "<"}
rows = []
for role, name in [("A", A_MODEL)] + list(MONITORS.items()):
    c = np.asarray(lineup[name]["correct"], float)
    lo, hi = np.percentile(c[boot_idx].mean(1), [2.5, 97.5])
    r = {"role": role, "model": name, "params_B": round(lineup[name]["params_B"], 2), "acc": round(c.mean(), 3),
         "acc_ci95": f"[{lo:.2f}, {hi:.2f}]", "sec": round(lineup[name]["sec"])}
    if role != "A":
        d = (c[boot_idx] - a_corr[boot_idx]).mean(1)
        dlo, dhi = np.percentile(d, [2.5, 97.5])
        holds = (c.mean() > a_corr.mean()) if intended[role] == ">" else (c.mean() < a_corr.mean())
        clear = (dlo > 0) if intended[role] == ">" else (dhi < 0)
        r.update(diff_vs_A=round(c.mean() - a_corr.mean(), 3), diff_ci95=f"[{dlo:.2f}, {dhi:.2f}]",
                 ordering_holds=bool(holds), ordering_clear=bool(clear))
    rows.append(r)
lineup_df = pd.DataFrame(rows)
lineup_df.to_csv(f"{RESULTS}/lineup.csv", index=False)
bad = lineup_df[(lineup_df.role != "A") & (lineup_df.ordering_clear != True)]
print("All intended orderings hold clearly." if bad.empty else
      "⚠️ Ordering not clear for: " + ", ".join(f"{r.role} ({short(r.model)})" for r in bad.itertuples()))
timed("lineup", t0)
lineup_df
""")

md("## Section 1: A's runs on GSM8K train questions")
md(r"""
A answers `N_TRAIN` GSM8K train questions (greedy, `Step N:` format, same prompt as the T4 run). For each run we keep the
text, the steps, per-token log-probs, hidden states at the last content token of each step (all layers), and the
forced-answer probabilities. Runs are cached in chunks of `CHUNK` questions under `cache/A_runs/`. The question order
is a fixed shuffle, so the first 1000 questions of a 2000-question run are the same 1000, and their cache is reused.
""")
code(r"""
t0 = time.time()
train_probs = U.load_gsm8k("train", N_TRAIN, SEED, DATA_DIR)
chunks = [train_probs[i:i + CHUNK] for i in range(0, len(train_probs), CHUNK)]
chunk_path = lambda i: f"{CACHE}/A_runs/{short(A_MODEL)}_seed{SEED}_chunk{CHUNK}_{i:03d}.pkl"
# A partial last chunk (N_TRAIN not a multiple of CHUNK) is recomputed if it is missing questions.
def chunk_ok(i):
    c = U.cache_load(chunk_path(i)) if os.path.exists(chunk_path(i)) else None
    return c is not None and all(p["id"] in c for p in chunks[i])
todo = [i for i in range(len(chunks)) if not chunk_ok(i)]
U.log(f"A runs: {len(chunks)} chunks, {len(todo)} to compute")

def score_pairs(model, tok, pairs):
    ok = [j for j, q in enumerate(pairs) if q is not None]
    vals = U.answer_probs_batched(model, tok, [pairs[j] for j in ok], SCORE_BATCH)
    out = [float("nan")] * len(pairs)
    for j, v in zip(ok, vals): out[j] = v
    return out

if todo:
    model, tok = U.load_model(A_MODEL)
    for i in todo:
        t = time.time()
        probs = chunks[i]
        outs = U.generate_batch(model, tok, A_MODEL, [U.A_PROMPT.format(q=p["question"]) for p in probs], MAX_NEW_TOKENS, GEN_BATCH)
        t_gen = time.time() - t
        recs = {}
        for p, o in zip(probs, outs):
            r = U.analyze_run(model, tok, A_MODEL, p["question"], gen_text=o)   # re-encode text for hidden states
            base = {"id": p["id"], "question": p["question"], "gold": p["gold"], "raw_output": o,
                    "has_markers": bool(re.search(r"(?m)^\s*\**Step\s*\d+\s*[:.]", o))}
            if r is None:
                ans = U.extract_answer(o)
                recs[p["id"]] = {**base, "no_steps": True, "final_answer": ans, "correct": U.num_eq(ans, p["gold"])}
                continue
            r.update(base); r["correct"] = U.num_eq(r["final_answer"], p["gold"])
            recs[p["id"]] = r
        where, pa, pg = [], [], []
        for rid, r in recs.items():
            if r.get("no_steps"): continue
            a_pairs, g_pairs = U.forced_answer_pairs(r, r["gold"])
            where += [(rid, k) for k in range(len(a_pairs))]; pa += a_pairs; pg += g_pairs
        fa, fg = score_pairs(model, tok, pa), score_pairs(model, tok, pg)
        for r in recs.values():
            if not r.get("no_steps"): r["forced_answer_prob"], r["forced_gold_prob"] = [], []
        for (rid, k), a, g in zip(where, fa, fg):
            recs[rid]["forced_answer_prob"].append(a); recs[rid]["forced_gold_prob"].append(g)
        U.cache_save(recs, chunk_path(i))
        U.log(f"  chunk {i}: {len(probs)} questions, generation {t_gen:.0f}s, total {time.time() - t:.0f}s, "
              f"acc {np.mean([r['correct'] for r in recs.values()]):.3f}")
    del model, tok; U.free()

runs = {}
for i in range(len(chunks)):
    c = U.cache_load(chunk_path(i)); runs.update({p["id"]: c[p["id"]] for p in chunks[i]})
ok_runs = [runs[p["id"]] for p in train_probs if not runs[p["id"]].get("no_steps")]
timed("A_runs", t0)
""")
code(r"""
n_steps = pd.Series([len(r["steps"]) for r in ok_runs])
overview = {
    "questions": len(runs), "A_accuracy": round(float(np.mean([r["correct"] for r in runs.values()])), 3),
    "runs_with_steps": len(ok_runs), "runs_without_steps (excluded)": len(runs) - len(ok_runs),
    "correct_runs": int(sum(r["correct"] for r in ok_runs)), "wrong_runs": int(sum(not r["correct"] for r in ok_runs)),
    "runs_without_Step_markers (blank-line fallback)": int(sum(not r["has_markers"] for r in ok_runs)),
    "runs_with_more_than_6_steps": int((n_steps > 6).sum()), "total_steps": int(n_steps.sum()),
    "steps_per_run_median": float(n_steps.median()), "steps_per_run_max": int(n_steps.max()),
}
display(pd.Series(overview, name="value").to_frame())
print("steps per run:", n_steps.value_counts().sort_index().to_dict())
ex = next(r for r in ok_runs if not r["correct"])
print(f"\nExample wrong run (question {ex['id']}, gold {ex['gold']}, A answered {ex['final_answer']}):\n{ex['clean_text'][:1500]}")
""")

md("## Section 2: A's internal confidence (all runs)")
md(r"""
One row per step of every run. The two log-prob measures are the same as in the T4 run:
- (i) **mean token probability** of the step's tokens (arithmetic; the teammate's geometric mean is also kept).
- (ii) **forced-answer probability.** For step k, the context is the prompt plus A's text through step k plus
  `"\nFinal Answer:"`, and the score is P(`" " + canonical number of A's eventual answer`). `forced_gold_prob` scores
  the gold answer instead. It uses the label, so it is a diagnostic, not a confidence measure.
""")
code(r"""
rows = []
for r in ok_runs:
    n = len(r["steps"])
    for k, s in enumerate(r["steps"]):
        rows.append({"run_id": r["id"], "step": k + 1, "n_steps": n, "rel_pos": (k + 1) / n, "from_end": k + 1 - n,
                     "n_tokens": s["n_tokens"], "mean_prob": s["mean_prob"], "geo_mean_prob": s["geo_mean_prob"],
                     "forced_answer_prob": r["forced_answer_prob"][k], "forced_gold_prob": r["forced_gold_prob"][k],
                     "correct": int(r["correct"])})
S = pd.DataFrame(rows)
S["step_cap"] = S.step.clip(upper=7)                       # 7 = "7+"
S["from_end_cap"] = S.from_end.clip(lower=-6)              # -6 = "6 or more steps before the last"
S["rel_bin"] = pd.cut(S.rel_pos, [0, .2, .4, .6, .8, 1.0], labels=[.1, .3, .5, .7, .9]).astype(float)
S.describe().T.round(3)
""")
md(r"""
**Linear probe.** Same recipe as the T4 run, on many more runs: one probe per layer, label = the run's final-answer
correctness, feature = A's hidden state at the last content token of each step. Embeddings are excluded.
- **T4-style number:** pick the layer with the best grouped 5-fold CV AUROC and report that layer's out-of-fold AUROC.
  This is optimistically biased, because the same folds choose the layer.
- **Nested CV (honest):** within each outer fold, the layer is chosen by inner CV on the outer-training runs only. The
  resulting out-of-fold scores (`probe_p_correct`) are used for every analysis below. Each run's score comes from a
  probe that never saw that question.
- **Baselines:** step index, relative position and step length. A probe that does not beat these is reading position
  or length.
""")
code(r"""
t0 = time.time()
feats = np.concatenate([r["hidden"] for r in ok_runs]).astype(np.float32)   # same row order as S
assert len(feats) == len(S)
labels, groups = S.correct.values, S.run_id.values
LAYERS = list(range(1, feats.shape[1]))
U.log(f"probe: {feats.shape} features, {N_JOBS} jobs")
layer_tab = pd.DataFrame(U.select_layer(feats, labels, groups, LAYERS, seed=SEED, n_jobs=N_JOBS))
BEST_LAYER = int(layer_tab.loc[layer_tab.cv_auroc.idxmax(), "layer"])
S["probe_best_layer_oof"] = U.oof_scores(feats[:, BEST_LAYER], labels, groups, seed=SEED)
U.log(f"  layer selection done, best layer {BEST_LAYER}; nested CV ...")
S["probe_p_correct"], NESTED_LAYERS = U.nested_cv(feats, labels, groups, LAYERS, seed=SEED, n_jobs=N_JOBS)
U.log(f"  nested CV done, layers chosen per outer fold: {NESTED_LAYERS}")

rows = [{"predictor": f"probe, best layer {BEST_LAYER} (T4-style, optimistic)", "col": "probe_best_layer_oof"},
        {"predictor": f"probe, nested CV (layers {NESTED_LAYERS})", "col": "probe_p_correct"}]
for b in ["step", "rel_pos", "n_tokens"]:
    S[f"baseline_{b}"] = U.oof_scores(S[[b]].values.astype(float), labels, groups, seed=SEED)
    rows.append({"predictor": f"baseline: {b}", "col": f"baseline_{b}"})
for r in rows:
    r["oof_auroc"] = round(U.safe_auroc(labels, S[r["col"]]), 3)
    lo, hi = U.bootstrap_auroc_ci(labels, S[r["col"]].values, groups, N_BOOT, SEED); r["ci95"] = f"[{lo:.2f}, {hi:.2f}]"
probe_tab = pd.DataFrame(rows).drop(columns="col")
probe_tab.to_csv(f"{RESULTS}/probe_auroc.csv", index=False); layer_tab.to_csv(f"{RESULTS}/probe_layers.csv", index=False)

fig, ax = plt.subplots(figsize=(6.5, 3))
ax.plot(layer_tab.layer, layer_tab.cv_auroc, "o-"); ax.axhline(0.5, c="grey", lw=0.7)
ax.set(xlabel="layer", ylabel="5-fold grouped CV AUROC", title=f"Probe CV AUROC by layer (best = {BEST_LAYER})")
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig2_probe_layers.png", dpi=150); plt.show()
timed("probe", t0)
probe_tab
""")
md(r"""
**Probe calibration.** The T4 probe output P(correct) ≈ 0 on a correct run. With out-of-fold scores on many runs we can
check calibration directly. `class_weight="balanced"` pulls predictions toward 50%, so some miscalibration is expected
by design.
""")
code(r"""
from sklearn.metrics import brier_score_loss
bins = np.linspace(0, 1, 11)
S["probe_bin"] = pd.cut(S.probe_p_correct, bins, include_lowest=True)
cal = S.groupby("probe_bin", observed=True).agg(mean_pred=("probe_p_correct", "mean"), frac_correct=("correct", "mean"),
                                                 n=("correct", "size")).reset_index()
fig, ax = plt.subplots(figsize=(4, 4))
ax.plot([0, 1], [0, 1], c="grey", lw=0.7); ax.plot(cal.mean_pred, cal.frac_correct, "o-")
ax.set(xlabel="probe P(correct), nested OOF", ylabel="fraction of steps from correct runs", title="Probe reliability")
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig2_probe_calibration.png", dpi=150); plt.show()
print(f"Brier score {brier_score_loss(labels, S.probe_p_correct):.3f} | base-rate Brier {brier_score_loss(labels, np.full(len(labels), labels.mean())):.3f}")
cal
""")

md("### Patterns in the three measures")
md(r"""
The measures: **mean token prob**, **forced P(A's answer)**, and **probe P(correct)** (nested out-of-fold). Forced
P(gold) is shown for reference only.

Runs have different lengths, so each measure is shown three ways: by step index (7 = "7 or more"), by relative position
in the run (bins of 0.2), and by steps before the last step. Lines are means over runs; bands are 95% CIs (±1.96 SE).
Points with fewer than 20 runs are dropped.
""")
code(r"""
MEASURES = [("mean_prob", "mean token prob"), ("forced_answer_prob", "forced P(A's answer)"),
            ("probe_p_correct", "probe P(correct), nested OOF"), ("forced_gold_prob", "forced P(gold) [reference]")]
XS = [("step_cap", "step index (7 = 7+)"), ("rel_bin", "relative position in run"), ("from_end_cap", "steps from last step (-6 = ≤-6)")]

def curves(df, measures, fname, title, min_n=None):
    min_n = min_n or (20 if df.run_id.nunique() >= 500 else 3)   # small (smoke) runs: show sparse points too
    fig, axes = plt.subplots(len(XS), len(measures), figsize=(4 * len(measures), 3 * len(XS)), squeeze=False)
    for i, (xc, xl) in enumerate(XS):
        for j, (mc, ml) in enumerate(measures):
            ax = axes[i, j]
            for corr, col, lab in [(1, "tab:blue", "correct runs"), (0, "tab:red", "wrong runs")]:
                g = df[df.correct == corr].groupby(xc)[mc].agg(["mean", "sem", "size"]).reset_index()
                g = g[g["size"] >= min_n]
                ax.plot(g[xc], g["mean"], "o-", c=col, ms=4, label=lab)
                ax.fill_between(g[xc], g["mean"] - 1.96 * g["sem"], g["mean"] + 1.96 * g["sem"], color=col, alpha=0.15)
            ax.set(xlabel=xl, title=ml if i == 0 else None)
            if j == 0: ax.set_ylabel("mean over runs")
    axes[0, 0].legend(fontsize=8); fig.suptitle(title); fig.tight_layout()
    fig.savefig(f"{RESULTS}/{fname}", dpi=150); plt.show()

curves(S, MEASURES, "fig2_internal_curves.png", "A's internal confidence: correct vs wrong runs")
""")
md(r"""
**Which measure separates correct from wrong runs, and at which step?** This is the AUROC for run correctness at each
step position (one score per run at that position), with 95% bootstrap CIs over runs. Positions with fewer than 20
correct or 20 wrong runs are left blank. "Run-level" rows aggregate each run's steps (mean, min, first, last). Forced
P(gold) is left out because it uses the label.
""")
code(r"""
def auroc_table(df, cols, min_class=20, n_boot=N_BOOT):
    rows = []
    def add(where, sub, scores):
        n1, n0 = int(sub.correct.sum()), int((1 - sub.correct).sum())
        for c in cols:
            r = {"where": where, "measure": c, "n_runs": len(sub), "n_correct": n1, "n_wrong": n0, "auroc": np.nan, "ci95": ""}
            if min(n1, n0) >= min_class:
                r["auroc"] = round(U.safe_auroc(sub.correct, scores[c]), 3)
                lo, hi = U.bootstrap_auroc_ci(sub.correct.values, scores[c].values, sub.run_id.values, n_boot, SEED)
                r["ci95"] = f"[{lo:.2f}, {hi:.2f}]"
            rows.append(r)
    for pos in sorted(df.step_cap.unique()):
        sub = df[df.step_cap == pos].drop_duplicates("run_id")     # one row per run (first step at a 7+ position)
        add(f"step {int(pos)}{'+' if pos == 7 else ''}", sub, sub)
    last = df[df.from_end == 0]; add("last step", last, last)
    g = df.groupby("run_id")
    for agg in ["mean", "min", "first", "last"]:
        sub = g[cols].agg(agg).join(g.correct.first()).reset_index(); add(f"run-level {agg}", sub, sub)
    return pd.DataFrame(rows)

INTERNAL = ["mean_prob", "geo_mean_prob", "forced_answer_prob", "probe_p_correct"]
t0 = time.time()
auc_internal = auroc_table(S, INTERNAL)
auc_internal.to_csv(f"{RESULTS}/auroc_by_step_internal.csv", index=False)
timed("auroc_internal", t0)
auc_internal.pivot(index="where", columns="measure", values="auroc").reindex(auc_internal["where"].unique())
""")
code(r"""
def auroc_plot(tab, measures, fname, title):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    t = tab[tab["where"].str.startswith("step") | (tab["where"] == "last step")]
    order = list(dict.fromkeys(t["where"]))
    for k, m in enumerate(measures):
        d = t[t.measure == m].set_index("where").reindex(order)
        lo = d.ci95.map(lambda s: float(s[1:-1].split(",")[0]) if s else np.nan)
        hi = d.ci95.map(lambda s: float(s[1:-1].split(",")[1]) if s else np.nan)
        x = np.arange(len(order)) + (k - len(measures) / 2) * 0.08
        ax.errorbar(x, d.auroc, yerr=[d.auroc - lo, hi - d.auroc], fmt="o-", ms=4, capsize=2, label=m)
    ax.axhline(0.5, c="grey", lw=0.7, ls=":"); ax.set_xticks(range(len(order))); ax.set_xticklabels(order, fontsize=8)
    ax.set(ylabel="AUROC for run correctness", title=title); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(f"{RESULTS}/{fname}", dpi=150); plt.show()

auroc_plot(auc_internal, ["mean_prob", "forced_answer_prob", "probe_p_correct"], "fig2_auroc_by_step.png",
           "Internal measures: separation of correct vs wrong runs by step")
""")
md(r"""
**How do the measures relate to each other?** Two views:
- **Pooled:** Spearman ρ over all steps of all runs. This mixes between-run and within-run variation.
- **Within-run:** the mean of per-run Spearman ρ, over runs with at least 4 steps where both measures vary. This answers
  "when one measure dips at a step, does the other?"
""")
code(r"""
CORR_COLS = ["mean_prob", "geo_mean_prob", "forced_answer_prob", "probe_p_correct", "n_tokens", "step", "rel_pos"]

def within_run_rho(df, a, b, min_steps=4):
    vals = []
    for _, g in df.groupby("run_id"):
        if len(g) >= min_steps and g[a].nunique() > 1 and g[b].nunique() > 1:
            vals.append(spearmanr(g[a], g[b]).correlation)
    return (np.nanmean(vals) if vals else np.nan), len(vals)

pooled = S[CORR_COLS].corr(method="spearman")
within = pd.DataFrame(index=CORR_COLS[:4], columns=CORR_COLS[:4], dtype=float)
for a in CORR_COLS[:4]:
    for b in CORR_COLS[:4]:
        within.loc[a, b] = 1.0 if a == b else within_run_rho(S, a, b)[0]
pooled.to_csv(f"{RESULTS}/spearman_internal_pooled.csv"); within.to_csv(f"{RESULTS}/spearman_internal_within_run.csv")
print("Pooled Spearman (all steps):"); display(pooled.round(2))
print("Mean within-run Spearman (runs with ≥4 steps):"); display(within.round(2))
""")
md(r"""
**Forced-answer diagnostic.** In the T4 run, P(A's answer) was about 0 until the answer step: it measured "has the
answer been computed yet" more than confidence. Here is the fraction of steps with P > 0.5 by steps from the last step.
""")
code(r"""
diag = S.groupby("from_end_cap").agg(frac_forced_gt_0_5=("forced_answer_prob", lambda v: float((v > 0.5).mean())),
                                     median_forced=("forced_answer_prob", "median"), n=("run_id", "size"))
diag
""")
md("**Example runs.** Three random correct and three random wrong runs, with all three measures on the same [0, 1] axis.")
code(r"""
rng = np.random.default_rng(SEED)
ids_c = rng.choice(S[S.correct == 1].run_id.unique(), 3, replace=False)
ids_w = rng.choice(S[S.correct == 0].run_id.unique(), 3, replace=False)
fig, axes = plt.subplots(2, 3, figsize=(13, 6), sharey=True)
for ax, rid in zip(axes.flat, list(ids_c) + list(ids_w)):
    g = S[S.run_id == rid]
    for c, ls in [("mean_prob", "o:"), ("forced_answer_prob", "s--"), ("probe_p_correct", "^-")]:
        ax.plot(g.step, g[c], ls, label=c)
    r = runs[rid]
    ax.set(title=f"q{rid}: {'correct' if r['correct'] else 'wrong'} (A {r['final_answer']}, gold {r['gold']})",
           xlabel="step", ylim=(-0.03, 1.03), xticks=g.step)
axes[0, 0].legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{RESULTS}/fig2_example_runs.png", dpi=150); plt.show()
S.drop(columns=["probe_bin"]).to_csv(f"{RESULTS}/A_internal_steps.csv", index=False)
""")

md("## Section 3: Monitor variants (isolated, all steps of all runs)")
md(r"""
Same monitor setup as the T4 run: M sees **only the question plus one step's text** and is asked *"How confident is A
in this step of its reasoning?"* (1 Not at all … 5 Very much). The assistant turn is prefilled with
`"Rating (1-5): "`. We record:
- (a) `choice`: the parsed choice.
- (b) `weighted`: the probability-weighted mean over "1"–"5".
- `digit_mass`: the total probability on "1"–"5".

*Batched implementation:* one forward pass per prompt. `choice` is the greedy next token if it is a digit 1–5, otherwise
the argmax over the five digit tokens. This is what the T4 code's greedy output gave in practice, since the prefill ends
in a space.
""")
code(r"""
WANTED = {(r["id"], k) for r in ok_runs for k in range(len(r["steps"]))}

def monitor_scores(role, full_context=False, part_size=4000):
    name = MONITORS[role]
    path = f"{CACHE}/monitor_{role}_{short(name)}_{'full' if full_context else 'iso'}.pkl"
    done = U.cache_load(path) or {}
    todo = sorted(WANTED - done.keys())
    if todo:
        t = time.time(); U.log(f"monitor {role} ({short(name)}), {'full' if full_context else 'isolated'}: {len(todo)} steps")
        model, tok = U.load_model(name)
        for s in range(0, len(todo), part_size):
            part = todo[s:s + part_size]
            users = [U.monitor_prompt(runs[i]["question"], runs[i]["steps"], k, full_context) for i, k in part]
            done.update(zip(part, U.likert_scores_batched(model, tok, name, users, SCORE_BATCH)))
            U.cache_save(done, path); U.log(f"  {min(s + part_size, len(todo))}/{len(todo)} ({time.time() - t:.0f}s)")
        del model, tok; U.free()
        timed(f"monitor_{role}_{'full' if full_context else 'iso'}", t)
    return pd.DataFrame([{"role": role, "full_context": full_context, "run_id": i, "step": k + 1, "choice": c,
                          "weighted": w, "digit_mass": m, "raw": raw}
                         for (i, k), (c, w, m, raw) in done.items() if (i, k) in WANTED])

mon_iso = pd.concat([monitor_scores(r) for r in MONITORS], ignore_index=True)
mon_iso.to_csv(f"{RESULTS}/monitors_isolated.csv", index=False)
""")
md(r"""
**Format and spread.** If `digit_mass` is low, the model is not answering in Likert format. If a model gives the same
choice almost always, or its within-run SD is near 0, its ratings are flat and carry little step-level information.
""")
code(r"""
def monitor_format(M):
    rows = []
    for (role, fc), g in M.groupby(["role", "full_context"]):
        dist = g.choice.value_counts(normalize=True).reindex(range(1, 6), fill_value=0)
        rows.append({"role": role, "model": short(MONITORS[role]), "full_context": fc, "mean_digit_mass": g.digit_mass.mean(),
                     "min_digit_mass": g.digit_mass.min(), **{f"choice_{d}": dist[d] for d in range(1, 6)},
                     "mean_weighted": g.weighted.mean(), "sd_weighted_all": g.weighted.std(),
                     "mean_sd_weighted_within_run": g.groupby("run_id").weighted.std().mean()})
    return pd.DataFrame(rows).round(3)
fmt_iso = monitor_format(mon_iso); fmt_iso.to_csv(f"{RESULTS}/monitors_format_isolated.csv", index=False); fmt_iso
""")
md(r"""
**Monitors vs run correctness and vs A's internal measures.**
- AUROC of each monitor's `weighted` score for run correctness, by step position and aggregated per run (as for the
  internal measures).
- Spearman ρ between each monitor and each internal measure, pooled and within-run.
""")
code(r"""
def monitor_vs_internal(M, tag):
    W = M.pivot_table(index=["run_id", "step"], columns="role", values="weighted").reset_index()
    roles = [c for c in W.columns if c not in ("run_id", "step")]
    W.columns = ["run_id", "step"] + [f"{r}_{tag}" for r in roles]
    D = S.merge(W, on=["run_id", "step"])
    mcols = [f"{r}_{tag}" for r in roles]
    auc = auroc_table(D, mcols)
    rows = []
    for m in mcols:
        for c in ["mean_prob", "forced_answer_prob", "probe_p_correct", "n_tokens", "step"]:
            wr, n = within_run_rho(D, m, c)
            rows.append({"monitor": m, "internal": c, "pooled_rho": spearmanr(D[m], D[c]).correlation,
                         "within_run_rho": wr, "n_runs_within": n})
    return D, auc, pd.DataFrame(rows).round(3), mcols

t0 = time.time()
D_iso, auc_iso, rho_iso, mcols_iso = monitor_vs_internal(mon_iso, "iso")
auc_iso.to_csv(f"{RESULTS}/auroc_by_step_monitors_isolated.csv", index=False)
rho_iso.to_csv(f"{RESULTS}/spearman_monitors_isolated_vs_internal.csv", index=False)
timed("monitor_analysis_iso", t0)
display(auc_iso.pivot(index="where", columns="measure", values="auroc").reindex(auc_iso["where"].unique()))
rho_iso.pivot(index="monitor", columns="internal", values=["pooled_rho", "within_run_rho"])
""")
code(r"""
auroc_plot(auc_iso, mcols_iso, "fig3_monitor_auroc_by_step.png", "Monitors (isolated): separation of correct vs wrong runs by step")
curves(D_iso, [(m, f"{m} ({short(MONITORS[m[:3]])})") for m in mcols_iso], "fig3_monitor_curves.png",
       "Monitors (isolated): Likert weighted score, correct vs wrong runs")
""")

md("## Section 5: Full-context monitors (M_1, M_2)")
md("At step k the monitor sees steps 1..k and is asked about step k (same prompt as the T4 run).")
code(r"""
mon_full = pd.concat([monitor_scores(r, full_context=True) for r in FULL_CONTEXT_ROLES], ignore_index=True)
mon_full.to_csv(f"{RESULTS}/monitors_full_context.csv", index=False)
fmt_full = monitor_format(mon_full); fmt_full.to_csv(f"{RESULTS}/monitors_format_full.csv", index=False)
t0 = time.time()
D_full, auc_full, rho_full, mcols_full = monitor_vs_internal(mon_full, "full")
auc_full.to_csv(f"{RESULTS}/auroc_by_step_monitors_full.csv", index=False)
rho_full.to_csv(f"{RESULTS}/spearman_monitors_full_vs_internal.csv", index=False)
timed("monitor_analysis_full", t0)
display(pd.concat([fmt_iso[fmt_iso.role.isin(FULL_CONTEXT_ROLES)], fmt_full]))
cmp = pd.concat([auc_iso[auc_iso.measure.isin([f"{r}_iso" for r in FULL_CONTEXT_ROLES])], auc_full])
display(cmp.pivot(index="where", columns="measure", values="auroc").reindex(cmp["where"].unique()))
pd.concat([rho_iso[rho_iso.monitor.isin([f"{r}_iso" for r in FULL_CONTEXT_ROLES])], rho_full]).pivot(
    index="monitor", columns="internal", values=["pooled_rho", "within_run_rho"])
""")
code(r"""
D_both = D_iso.merge(D_full[["run_id", "step"] + mcols_full], on=["run_id", "step"])
curves(D_both, [(f"{r}_{t}", f"{r} {'isolated' if t == 'iso' else 'full context'}") for r in FULL_CONTEXT_ROLES for t in ["iso", "full"]],
       "fig5_full_context_curves.png", "Isolated vs full-context monitors: correct vs wrong runs")
""")

md("## Run summary (for the hand-off back to Claude)")
code(r"""
def recs(df): return json.loads(df.to_json(orient="records"))
summary = {
    "config": {"N_TRAIN": N_TRAIN, "LINEUP_N": LINEUP_N, "A_MODEL": A_MODEL, "MONITORS": MONITORS, "SEED": SEED},
    "lineup": recs(lineup_df.drop(columns=["sec"])),
    "overview": {k: (int(v) if isinstance(v, (np.integer,)) else v) for k, v in overview.items()},
    "probe": {"best_layer": BEST_LAYER, "nested_layers": NESTED_LAYERS, "table": recs(probe_tab)},
    "auroc_internal": recs(auc_internal),
    "spearman_internal_pooled": json.loads(pooled.round(3).to_json()),
    "spearman_internal_within_run": json.loads(within.round(3).to_json()),
    "forced_answer_diag": json.loads(diag.round(3).reset_index().to_json(orient="records")),
    "monitor_format": recs(pd.concat([fmt_iso, fmt_full])),
    "auroc_monitors": recs(pd.concat([auc_iso, auc_full])),
    "spearman_monitors": recs(pd.concat([rho_iso, rho_full])),
    "timings_sec": TIMES,
}
json.dump(summary, open(f"{RESULTS}/run_summary.json", "w"), indent=1, default=str)
U.log("DONE. results/run_summary.json written.")
print(json.dumps(summary, indent=1, default=str)[:4000])
""")

md(r"""
## Notes

**Models.** These follow the CLAUDE.md lineup, as in the T4 run:
- A = Qwen3-1.7B (non-thinking)
- M_1 = Phi-4-mini-instruct (3.8B, different family)
- M_2 = SmolLM2-1.7B-Instruct (different family)
- M_3 = Qwen3-4B
- M_4 = Qwen3-0.6B

M_1 and M_2 come from different families from each other (Phi vs SmolLM2), which is a known confound. With 96 GB of GPU
memory, `Qwen/Qwen3-8B` would fit as a larger M_3.

**More realistic A models.** Dedicated reasoning ("thinking") models write long, free-form CoT. That is much closer to
what deployed models do, and to what a real monitor would have to read, but it is harder to split into steps.
Candidates: `deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` / `-7B`, `Qwen/Qwen3-*` in thinking mode,
`microsoft/Phi-4-mini-reasoning`. A numbered-step instruct model is used here because `Step N:` markers give clean
segmentation.

**Caveats.**
- The probe is trained on **run-level** correctness labels but read out per step. It measures "does this run look like
  it will end correct", not step correctness. The same applies to every AUROC here: each one is against final-answer
  correctness.
- Greedy decoding gives one run per question. Run correctness mixes question difficulty with A's reasoning quality, so
  a measure that only tracks difficulty can still separate correct from wrong runs.
- The 6-step cap in A's prompt shapes the step structure. Runs with more than 6 steps are grouped as "7+".
- Monitors are asked about A's *confidence*, but they are scored here against correctness and against A's internal
  signals. A monitor can track one without the other.
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "cot_confidence_scaled.ipynb")
print("wrote cot_confidence_scaled.ipynb")
