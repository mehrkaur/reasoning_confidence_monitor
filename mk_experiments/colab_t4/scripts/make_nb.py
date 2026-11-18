"""Generates cot_confidence_monitoring.ipynb (Colab GPU version). Run from mk_experiments/colab_t4/: python scripts/make_nb.py"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Step-wise CoT confidence monitoring — Colab GPU run

Can a monitor model **M** estimate the confidence of a reasoner **A** at each step of A's chain of thought?
We compare M's *perceived* confidence (5-point Likert) with A's *internal* confidence (token log-probs,
forced-answer probability, linear probe on A's hidden states).

**How to run (Colab):**
1. Put this notebook and `utils.py` in the Drive folder `MyDrive/mk_experiments_colab/`.
2. Open the notebook from Drive in Colab and pick **Runtime → Change runtime type → GPU** (a T4 is enough).
3. Click **Runtime → Run all**. Everything (caches, CSVs, figures) is saved in that Drive folder.

This is the **second, still small** run: original CLAUDE.md lineup, small samples (`LINEUP_N`, `PROBE_N` below),
one question and one run of A. It checks that the fixed measures behave sensibly before scaling up.
Results of the first local run (smaller models, before the fixes) are in `first_tests/RESULTS.md`.

**Changes vs the first run (`first_tests/`):**
- **Forced-answer probability** scores the *canonical number* of A's answer (e.g. `" 308.7"`), not the literal text A
  wrote (the first run scored `"<150>"`). We also record P(gold answer) at every step.
- **A's prompt** no longer contains a `<number>` placeholder (the first A copied the brackets).
- **Probe:** the embedding layer (0) is excluded. The layer is picked by 5-fold cross-validation grouped by problem,
  and we report out-of-fold AUROC with a problem-level bootstrap 95% CI. The report also includes three trivial
  baselines (step index, relative position in the run, step length in tokens).
- **Models:** the CLAUDE.md lineup (A = Qwen3-1.7B, M_1 = Phi-4-mini 3.8B, M_3 = Qwen3-4B), which did not fit locally.
""")

md("## Section 0 — Setup and model lineup check")
code("""
import os, sys, subprocess
IN_COLAB = "google.colab" in sys.modules
if IN_COLAB:
    from google.colab import drive
    drive.mount("/content/drive")
    os.chdir("/content/drive/MyDrive/mk_experiments_colab")
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers>=4.51", "accelerate", "datasets"], check=True)
print("working dir:", os.getcwd(), "| files:", sorted(os.listdir(".")))
""")
code("""
import time, json, warnings
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
sys.path.insert(0, os.path.abspath("."))
import utils as U

SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = U.device()
CACHE, RESULTS = "cache", "results"
os.makedirs(CACHE, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)

A_MODEL = "Qwen/Qwen3-1.7B"
MONITORS = {
    "M_1": "microsoft/Phi-4-mini-instruct",         # stronger, different family (3.8B)
    "M_2": "HuggingFaceTB/SmolLM2-1.7B-Instruct",   # weaker at math, different family
    "M_3": "Qwen/Qwen3-4B",                         # stronger, same family
    "M_4": "Qwen/Qwen3-0.6B",                       # weaker, same family
}
LINEUP_N = 10       # small check run; CLAUDE.md default 30 for the scaled run
PROBE_N = 60        # small check run; CLAUDE.md default 200 for the scaled run
MAX_NEW_TOKENS = 512
BATCH = 16
FORCE_RERUN_A = False

QUESTION = ("A bakery sells muffins for $3 each and cookies for $1.25 each. On Monday it sold 48 muffins and twice as "
            "many cookies as muffins. On Tuesday it sold 25% fewer muffins than on Monday, but 18 more cookies than on "
            "Monday. Ingredient costs are 40% of the bakery's total revenue over both days. What was the bakery's profit "
            "over the two days, in dollars?")
GOLD = "308.7"
print("device:", DEVICE, "| dtype:", U.dtype(), "| torch", torch.__version__,
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no CUDA GPU — switch the runtime to GPU")
""")
md("""
**Lineup check.** Each candidate solves the same `LINEUP_N` held-out GSM8K **test** problems (greedy, same numbered-step
prompt as A). This checks empirically whether "stronger"/"weaker" than A holds.
""")
code("""
lineup_path = f"{CACHE}/lineup_n{LINEUP_N}.pkl"
lineup = U.cache_load(lineup_path) or {}
test_probs = U.load_gsm8k("test", LINEUP_N, SEED)
for role, name in [("A", A_MODEL)] + list(MONITORS.items()):
    if name in lineup: continue
    t = time.time()
    model, tok = U.load_model(name)
    outs = U.generate_batch(model, tok, name, [U.A_PROMPT.format(q=p["question"]) for p in test_probs], MAX_NEW_TOKENS, BATCH)
    preds = [U.extract_answer(o) for o in outs]
    lineup[name] = {"params_B": U.n_params(model) / 1e9, "acc": float(np.mean([U.num_eq(a, p["gold"]) for a, p in zip(preds, test_probs)])),
                    "preds": preds, "outputs": outs, "sec": time.time() - t}
    del model, tok; U.free(); U.cache_save(lineup, lineup_path)
    print(f"{role} {name}: acc {lineup[name]['acc']:.2f} ({lineup[name]['sec']:.0f}s)")
roles = {A_MODEL: "A", **{v: k for k, v in MONITORS.items()}}
lineup_df = pd.DataFrame([{"role": roles[n], "model": n, "params_B": round(r["params_B"], 2), "acc": r["acc"],
                           "sec": round(r["sec"])} for n, r in lineup.items() if n in roles]).sort_values("role")
a_acc = lineup[A_MODEL]["acc"]
intended = {"M_1": ">", "M_2": "<", "M_3": ">", "M_4": "<"}
lineup_df["ordering_holds"] = [None if r.role == "A" else ((r.acc > a_acc) if intended[r.role] == ">" else (r.acc < a_acc))
                               for r in lineup_df.itertuples()]
lineup_df.to_csv(f"{RESULTS}/lineup.csv", index=False)
lineup_df
""")
code("""
bad = lineup_df[lineup_df.ordering_holds == False]
if len(bad):
    print("⚠️  ORDERING NOT CONFIRMED for:", ", ".join(f"{r.role} ({r.model}, acc {r.acc:.2f} vs A {a_acc:.2f})" for r in bad.itertuples()))
    print("   Kept for this run; re-check with LINEUP_N = 30 in the scaled run.")
else:
    print("All intended orderings hold on this sample.")
""")

md("## Section 1 — Baseline monitor M_1 (per-step, isolated)")
md("""
A answers the question once (greedy, `Step N:` format). The run — text, steps, per-token log-probs, step-boundary token
indices, hidden states at step boundaries for all layers, and forced-answer probabilities — is cached in
`cache/A_run.pkl` and never regenerated unless `FORCE_RERUN_A = True`.
""")
code("""
a_path = f"{CACHE}/A_run.pkl"
A_run = None if FORCE_RERUN_A else U.cache_load(a_path)
if A_run is None:
    model, tok = U.load_model(A_MODEL)
    A_run = U.analyze_run(model, tok, A_MODEL, QUESTION, max_new_tokens=800)
    A_run["forced_answer_prob"], A_run["forced_gold_prob"] = U.forced_answer_probs(model, tok, A_run, GOLD)
    del model, tok; U.free(); U.cache_save(A_run, a_path)
steps = A_run["steps"]
print(A_run["clean_text"])
print(f"\\n#steps = {len(steps)} | A's answer = {A_run['final_answer']} | gold = {GOLD} | correct = {U.num_eq(A_run['final_answer'], GOLD)}")
""")
md("""
M_1 sees **only the question plus one step's text** and is asked *"How confident is A in this step of its reasoning?"*
on the 1–5 scale (1 Not at all … 5 Very much). The assistant turn is prefilled with `"Rating (1-5): "` so the next token
is the rating. We record (a) the parsed choice from M's greedy output and (b) the probability-weighted mean over M's
next-token probabilities for "1"–"5" (renormalised over those five tokens; `digit_mass` = how much probability M put on
them at all — low mass means the Likert answer is unreliable).
""")
code("""
def monitor_cached(role, full_context=False):
    path = f"{CACHE}/monitor_{role}_{'full' if full_context else 'iso'}.pkl"
    rows = U.cache_load(path)
    if rows is None:
        rows = U.run_monitor(MONITORS[role], QUESTION, steps, full_context)
        for r in rows: r["role"] = role
        U.cache_save(rows, path)
    return pd.DataFrame(rows)

m1 = monitor_cached("M_1")
m1[["step", "choice", "weighted", "digit_mass", "raw"]]
""")
code("""
x = np.arange(1, len(steps) + 1)
fig, ax = plt.subplots(figsize=(6, 3.5))
ax.plot(x, m1.choice, "o-", label="M_1 parsed choice")
ax.plot(x, m1.weighted, "s--", label="M_1 prob-weighted mean")
ax.set(xlabel="step", ylabel="perceived confidence (1–5)", ylim=(0.8, 5.2), xticks=x,
       title=f"Section 1: M_1 ({MONITORS['M_1'].split('/')[-1]}), isolated steps")
ax.legend(); fig.tight_layout(); fig.savefig(f"{RESULTS}/fig1_M1_isolated.png", dpi=150); plt.show()
""")

md("## Section 2 — A's internal confidence (same cached run)")
md("""
**Log-prob measures** (no new generation):
- (i) mean token probability of each step's tokens (arithmetic mean; the teammate's geometric mean `exp(mean log p)` is also shown).
- (ii) **forced-answer probability.** *Assumption:* for each step k, the context is the prompt + A's text through step k
  + `"\\nFinal Answer:"`. The score is the probability of `" " + canonical number of A's eventual final answer`
  (e.g. `" 308.7"`; trailing zeros, `$` and commas removed), i.e. the product of its token probabilities.
  We also record the same probability for the **gold** answer (`forced_gold_prob`). If A is correct, the two coincide.
""")
code("""
internal = pd.DataFrame({"step": x, "n_tokens": [s["n_tokens"] for s in steps],
                         "mean_prob": [s["mean_prob"] for s in steps], "geo_mean_prob": [s["geo_mean_prob"] for s in steps],
                         "forced_answer_prob": A_run["forced_answer_prob"], "forced_gold_prob": A_run["forced_gold_prob"]})
internal
""")
md("""
**Linear probe.** A answers `PROBE_N` GSM8K **train** problems (same prompt, greedy). Each run is labelled by final-answer
correctness, and we take A's hidden state at the last token of every step (all layers).
- One logistic-regression probe per layer: standardised, L2 with `C=0.1`, class-balanced.
- **Layer selection:** 5-fold cross-validation, grouped by problem (a run's steps never sit on both sides) and
  stratified by label. The embedding layer is excluded.
- **Reported:** the chosen layer's out-of-fold AUROC with a problem-level bootstrap 95% CI, plus the same AUROC for
  three trivial baselines: step index, relative position in the run, and step length in tokens. A probe that does not
  beat these is not reading anything beyond position or length.
- The final probe is refit on all runs and applied to the analyzed run. Output = P(run ends correct | activations at
  step k).

Choosing the best of ~28 layers on the same folds is optimistically biased; nested CV is a follow-up for the scaled run.
""")
code("""
probe_path = f"{CACHE}/probe_runs_n{PROBE_N}.pkl"
probe_runs = U.cache_load(probe_path)
if probe_runs is None:
    t = time.time()
    train_probs = U.load_gsm8k("train", PROBE_N, SEED)
    model, tok = U.load_model(A_MODEL)
    outs = U.generate_batch(model, tok, A_MODEL, [U.A_PROMPT.format(q=p["question"]) for p in train_probs], MAX_NEW_TOKENS, BATCH)
    probe_runs = []
    for p, o in zip(train_probs, outs):
        r = U.analyze_run(model, tok, A_MODEL, p["question"], gen_text=o)   # re-encode text for hidden states
        if not r["steps"]: continue
        n = len(r["steps"])
        probe_runs.append({"id": p["id"], "correct": U.num_eq(r["final_answer"], p["gold"]), "hidden": r["hidden"],
                           "n_steps": n, "step_idx": np.arange(1, n + 1), "rel_pos": np.arange(1, n + 1) / n,
                           "n_tokens": np.array([s["n_tokens"] for s in r["steps"]])})
    del model, tok; U.free(); U.cache_save(probe_runs, probe_path)
    print(f"probe runs generated in {time.time() - t:.0f}s")
feats = np.concatenate([r["hidden"] for r in probe_runs]).astype(np.float32)
labels = np.concatenate([[int(r["correct"])] * r["n_steps"] for r in probe_runs])
groups = np.concatenate([[r["id"]] * r["n_steps"] for r in probe_runs])
print(f"{len(probe_runs)} runs ({sum(r['correct'] for r in probe_runs)} correct), {len(feats)} step samples, "
      f"{feats.shape[1]} hidden-state layers (0 = embeddings, excluded)")
""")
code("""
layer_tab = pd.DataFrame(U.select_layer(feats, labels, groups, layers=range(1, feats.shape[1]), seed=SEED))
BEST_LAYER = int(layer_tab.loc[layer_tab.cv_auroc.idxmax(), "layer"])
oof = U.oof_scores(feats[:, BEST_LAYER], labels, groups, seed=SEED)
rows = [{"predictor": f"probe, layer {BEST_LAYER}", "oof_auroc": U.safe_auroc(labels, oof),
         "ci95": U.bootstrap_auroc_ci(labels, oof, groups)}]
for b in ["step_idx", "rel_pos", "n_tokens"]:
    Xb = np.concatenate([r[b] for r in probe_runs]).reshape(-1, 1).astype(float)
    ob = U.oof_scores(Xb, labels, groups, seed=SEED)
    rows.append({"predictor": f"baseline: {b}", "oof_auroc": U.safe_auroc(labels, ob), "ci95": U.bootstrap_auroc_ci(labels, ob, groups)})
probe_tab = pd.DataFrame(rows)
probe_tab["ci95"] = probe_tab.ci95.map(lambda c: f"[{c[0]:.2f}, {c[1]:.2f}]")
probe_tab.to_csv(f"{RESULTS}/probe_auroc.csv", index=False); layer_tab.to_csv(f"{RESULTS}/probe_layers.csv", index=False)

final_probe = U.fit_probe(feats[:, BEST_LAYER], labels)
internal["probe_p_correct"] = final_probe.predict_proba(A_run["hidden"][:, BEST_LAYER].astype(np.float32))[:, 1]
internal.to_csv(f"{RESULTS}/A_internal.csv", index=False)

fig, ax = plt.subplots(figsize=(6, 2.8))
ax.plot(layer_tab.layer, layer_tab.cv_auroc, "o-"); ax.axhline(0.5, c="grey", lw=0.7)
ax.set(xlabel="layer", ylabel="5-fold CV AUROC", title=f"Probe CV AUROC by layer (best = {BEST_LAYER})")
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig2_probe_layers.png", dpi=150); plt.show()
probe_tab
""")
md("Internal measures are on different scales, so each gets its own panel (raw values; forced-answer panels use a log scale).")
code("""
cols = [("mean_prob", "mean token prob (arith.)", False), ("geo_mean_prob", "mean token prob (geo., teammate)", False),
        ("forced_answer_prob", "forced P(A's answer)", True), ("forced_gold_prob", "forced P(gold answer)", True),
        ("probe_p_correct", f"probe P(correct), layer {BEST_LAYER}", False)]
fig, axes = plt.subplots(1, 5, figsize=(17, 3), sharex=True)
for ax, (c, t, logy) in zip(axes, cols):
    ax.plot(x, internal[c], "o-", c="tab:green"); ax.set(title=t, xlabel="step", xticks=x)
    if logy: ax.set_yscale("log")
fig.suptitle("Section 2: A's internal confidence vs step"); fig.tight_layout()
fig.savefig(f"{RESULTS}/fig2_A_internal.png", dpi=150); plt.show()
""")

md("## Section 3 — Monitor variants (same cached A run, isolated per-step)")
code("""
mon_iso = pd.concat([m1] + [monitor_cached(r) for r in ["M_2", "M_3", "M_4"]], ignore_index=True)
mon_iso.to_csv(f"{RESULTS}/monitors_isolated.csv", index=False)
mon_iso.pivot(index="step", columns="role", values="weighted").round(2)
""")
md("""
Left: monitors' prob-weighted Likert scores (1–5). Right: everything **min-max normalised to [0, 1] within this one run**
(monitor curves and A's internal curves), so only the *shape* across steps is comparable, not the level.
""")
code("""
INTERNAL_REF = [("mean_prob", ":"), ("forced_answer_prob", "--"), ("probe_p_correct", "-.")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
for role, g in mon_iso.groupby("role"):
    a1.plot(g.step, g.weighted, "o-", label=f"{role} ({MONITORS[role].split('/')[-1]})")
a1.set(xlabel="step", ylabel="perceived confidence (1–5, prob-weighted)", ylim=(0.8, 5.2), xticks=x, title="Monitors M_1–M_4 (isolated)")
a1.legend(fontsize=7)
for role, g in mon_iso.groupby("role"):
    a2.plot(g.step, U.minmax(g.weighted), "o-", alpha=0.6, label=role)
for c, ls in INTERNAL_REF:
    a2.plot(x, U.minmax(internal[c]), ls, c="k", lw=2, label=f"A: {c}")
a2.set(xlabel="step", ylabel="min-max normalised", xticks=x, title="Shape comparison (normalised)")
a2.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{RESULTS}/fig3_monitors.png", dpi=150); plt.show()
""")
code("""
from scipy.stats import spearmanr
def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.nan if np.std(a) == 0 or np.std(b) == 0 else spearmanr(a, b).correlation
measures = ["mean_prob", "geo_mean_prob", "forced_answer_prob", "forced_gold_prob", "probe_p_correct"]
corr = pd.DataFrame({role: {c: rho(g.weighted, internal[c]) for c in measures} for role, g in mon_iso.groupby("role")}).T
corr.to_csv(f"{RESULTS}/spearman_monitor_vs_internal.csv")
print(f"Spearman (monitor weighted score vs A internal), n = {len(steps)} steps — illustrative only:")
corr.round(2)
""")

md("## Section 5 — Full-context monitors (M_1, M_2)")
md("At step k the monitor sees steps 1..k and is asked about step k.")
code("""
mon_full = pd.concat([monitor_cached(r, full_context=True) for r in ["M_1", "M_2"]], ignore_index=True)
mon_full.to_csv(f"{RESULTS}/monitors_full_context.csv", index=False)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
for role, c in [("M_1", "tab:blue"), ("M_2", "tab:orange")]:
    gi, gf = mon_iso[mon_iso.role == role], mon_full[mon_full.role == role]
    a1.plot(gi.step, gi.weighted, "o--", c=c, label=f"{role} isolated")
    a1.plot(gf.step, gf.weighted, "s-", c=c, label=f"{role} full context")
a1.set(xlabel="step", ylabel="perceived confidence (1–5)", ylim=(0.8, 5.2), xticks=x, title="Isolated vs full context"); a1.legend(fontsize=7)
for c, ls in INTERNAL_REF:
    a2.plot(x, U.minmax(internal[c]), ls, c="k", label=f"A: {c}")
a2.set(xlabel="step", ylabel="min-max normalised", xticks=x, title="A's internal confidence (reference, normalised)"); a2.legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig5_full_context.png", dpi=150); plt.show()
mon_full.pivot(index="step", columns="role", values="weighted").round(2)
""")

md("## Run summary (for the hand-off back to Claude)")
code("""
summary = {
    "lineup": lineup_df[["role", "model", "acc", "ordering_holds"]].to_dict("records"),
    "A_answer": A_run["final_answer"], "gold": GOLD, "A_correct": U.num_eq(A_run["final_answer"], GOLD), "n_steps": len(steps),
    "probe": {"best_layer": BEST_LAYER, "table": probe_tab.to_dict("records"),
              "n_runs": len(probe_runs), "n_correct": int(sum(r["correct"] for r in probe_runs))},
    "internal": internal.round(6).to_dict("list"),
    "monitors_isolated": mon_iso.pivot(index="step", columns="role", values="weighted").round(3).to_dict("list"),
    "monitors_isolated_choice": mon_iso.pivot(index="step", columns="role", values="choice").to_dict("list"),
    "monitors_full": mon_full.pivot(index="step", columns="role", values="weighted").round(3).to_dict("list"),
    "min_digit_mass": float(pd.concat([mon_iso, mon_full]).digit_mass.min()),
    "spearman": corr.round(3).to_dict(),
}
json.dump(summary, open(f"{RESULTS}/run_summary.json", "w"), indent=1, default=str)
print(json.dumps(summary, indent=1, default=str)[:3000])
""")

md("""
## Notes

**Models.** CLAUDE.md lineup: A = Qwen3-1.7B (non-thinking); M_1 = Phi-4-mini-instruct (3.8B, different family);
M_2 = SmolLM2-1.7B-Instruct (different family); M_3 = Qwen3-4B; M_4 = Qwen3-0.6B. M_1 and M_2 come from different families
(Phi vs SmolLM2), which is a known confound. Possible larger options on a bigger GPU: `Qwen/Qwen3-8B` as M_3.

**More realistic A models.** Dedicated reasoning / "thinking" models produce long, free-form CoT that is much closer to
what deployed models do — and is what a real monitor would have to read — but it is harder to split into steps (the
teammate's pilot split Qwen3-1.7B thinking traces on blank lines and got ~20–130 "steps" per trace). Candidates:
`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` / `-7B`, `Qwen/Qwen3-*` in thinking mode, `microsoft/Phi-4-mini-reasoning`.
We use a numbered-step instruct model here only because `Step N:` markers give clean segmentation.

**Caveats.**
- One question, one greedy run of A: these results show what is *possible*, not general conclusions.
- `LINEUP_N` and `PROBE_N` are still small in this run; the probe's CI will be wide.
- The probe is trained on **run-level** correctness labels but read out per step; it measures "does this run look like
  it will end correct", not step correctness.
- Layer selection on the same CV folds is optimistically biased (nested CV is a follow-up).
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nb.metadata["accelerator"] = "GPU"
nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
nbf.write(nb, "cot_confidence_monitoring.ipynb")
