import nbformat as nbf
nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

md("""
# Step-wise CoT confidence monitoring — tiny local pilot

Can a monitor model **M** estimate the confidence of a reasoner **A** at each step of A's chain of thought?
We compare M's *perceived* confidence (5-point Likert) with A's *internal* confidence (token log-probs,
forced-answer probability, linear probe on A's hidden states).

> **Scope warning.** This is a *framework smoke test*, run in ~20 min on a MacBook Air (M3, 16 GB, ~12 GB free disk).
> Every sample size is tiny (lineup check and probe training use a handful of problems), and there is **one question and
> one run of A**. The numbers show that the pipeline works and what is *possible*, not general conclusions.
> Scale up by raising `LINEUP_N` / `PROBE_N` in the config cell.

**How the caches were filled.** Long-lived Jupyter kernels on MPS slowed down badly across successive models
(GPU memory build-up), so each model job was run in its own process with `python scripts/precompute.py ...`, which
writes exactly the cache files this notebook reads. The notebook then runs every section from cache. With no cache,
the notebook computes everything itself; the code paths are identical.

See `DESIGN.md` (design + citations), `PLAN.md` (literature-backed plan) and `PROGRESS.md` (handoff notes).
""")

md("""
## Models used and why (deviation from CLAUDE.md default lineup)

The default lineup (A = Qwen3-1.7B, M_1 = Phi-4-mini 3.8B, M_3 = Qwen3-4B, …) needs ~24 GB of disk; only ~12 GB was free
and nothing could be deleted, and the user asked for the smallest models possible. So everything was shifted down one size:

| role | model | params | family | intended relation to A |
|---|---|---|---|---|
| A | `Qwen/Qwen3-0.6B` (non-thinking) | 0.6B | Qwen3 | — |
| M_1 | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | 1.7B | SmolLM2 | stronger, different family |
| M_2 | `HuggingFaceTB/SmolLM2-360M-Instruct` | 0.36B | SmolLM2 | weaker, different family |
| M_3 | `Qwen/Qwen3-1.7B` (non-thinking) | 1.7B | Qwen3 | stronger, same family |
| M_4 | `Qwen/Qwen2.5-0.5B-Instruct` | 0.5B | Qwen (previous gen.) | weaker, same family* |

\\*Qwen3 has no model smaller than 0.6B, so M_4 is the previous-generation Qwen2.5-0.5B (same lab, closely related
tokenizer/data, but not literally the same model family). M_1/M_2 are from a different family than each other's
counterparts M_3/M_4 — a known confound.

**Wanted but did not fit (Colab follow-up):** A = `Qwen/Qwen3-1.7B`; M_1 = `microsoft/Phi-4-mini-instruct` (3.8B);
M_2 = `HuggingFaceTB/SmolLM2-1.7B-Instruct`; M_3 = `Qwen/Qwen3-4B`; M_4 = `Qwen/Qwen3-0.6B`.
On a Colab GPU, also try `Qwen/Qwen3-8B` as M_3 and 200–500 probe problems.
""")

md("## Section 0 — Setup and model lineup check")
code("""
import os, sys, time, json, warnings
# Cap the MPS allocator: without this its cache keeps growing, macOS swaps, and swap fills the (nearly full) disk.
os.environ.setdefault("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "0.5")
os.environ.setdefault("PYTORCH_MPS_LOW_WATERMARK_RATIO", "0.4")
os.environ.setdefault("HF_HUB_OFFLINE", "1")   # all models are pre-downloaded; avoids download hangs
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch, matplotlib.pyplot as plt
sys.path.insert(0, os.path.abspath("."))
import utils as U

SEED = 0
torch.manual_seed(SEED); np.random.seed(SEED)
DEVICE = U.device()
CACHE, RESULTS = "cache", "results"
os.makedirs(CACHE, exist_ok=True); os.makedirs(RESULTS, exist_ok=True)

A_MODEL = "Qwen/Qwen3-0.6B"
MONITORS = {
    "M_1": "HuggingFaceTB/SmolLM2-1.7B-Instruct",   # stronger, different family
    "M_2": "HuggingFaceTB/SmolLM2-360M-Instruct",   # weaker, different family
    "M_3": "Qwen/Qwen3-1.7B",                       # stronger, same family
    "M_4": "Qwen/Qwen2.5-0.5B-Instruct",            # weaker, same family (previous generation)
}
LINEUP_N = 8        # CLAUDE.md default 30; tiny for the 20-minute smoke test
PROBE_N = 24        # CLAUDE.md default 200; tiny for the smoke test
MAX_NEW_TOKENS = 512
FORCE_RERUN_A = False

QUESTION = ("A bakery sells muffins for $3 each and cookies for $1.25 each. On Monday it sold 48 muffins and twice as "
            "many cookies as muffins. On Tuesday it sold 25% fewer muffins than on Monday, but 18 more cookies than on "
            "Monday. Ingredient costs are 40% of the bakery's total revenue over both days. What was the bakery's profit "
            "over the two days, in dollars?")
GOLD = "308.7"
print("device:", DEVICE, "| torch", torch.__version__)
""")
md("""
**Lineup check.** Each candidate solves the same `LINEUP_N` held-out GSM8K **test** problems (greedy, same numbered-step
prompt as A). This checks empirically whether "stronger"/"weaker" than A holds. With `LINEUP_N` this small, the accuracy
gaps are only indicative.
""")
code("""
lineup_path = f"{CACHE}/lineup_n{LINEUP_N}.pkl"
lineup = U.cache_load(lineup_path) or {}
test_probs = U.load_gsm8k("test", LINEUP_N, SEED)
for role, name in [("A", A_MODEL)] + list(MONITORS.items()):
    if name in lineup: continue
    t = time.time()
    model, tok = U.load_model(name)
    outs = U.generate_batch(model, tok, name, [U.A_PROMPT.format(q=p["question"]) for p in test_probs],
                            MAX_NEW_TOKENS, batch_size=4)
    preds = [U.extract_answer(o) for o in outs]
    lineup[name] = {"params_B": U.n_params(model) / 1e9, "acc": float(np.mean([U.num_eq(a, p["gold"]) for a, p in zip(preds, test_probs)])),
                    "preds": preds, "outputs": outs, "sec": time.time() - t}
    del model, tok; U.free(); U.cache_save(lineup, lineup_path)
roles = {A_MODEL: "A", **{v: k for k, v in MONITORS.items()}}
lineup_df = pd.DataFrame([{"role": roles[n], "model": n, "params_B": round(r["params_B"], 2), "acc": r["acc"],
                           "sec": round(r["sec"])} for n, r in lineup.items() if n in roles]).sort_values("role")
lineup_df.to_csv(f"{RESULTS}/lineup.csv", index=False)
a_acc = lineup[A_MODEL]["acc"]
intended = {"M_1": ">", "M_2": "<", "M_3": ">", "M_4": "<"}
lineup_df["ordering_holds"] = [None if r.role == "A" else ((r.acc > a_acc) if intended[r.role] == ">" else (r.acc < a_acc))
                               for r in lineup_df.itertuples()]
lineup_df
""")
code("""
bad = lineup_df[lineup_df.ordering_holds == False]
if len(bad):
    print("⚠️  ORDERING NOT CONFIRMED for:", ", ".join(f"{r.role} ({r.model}, acc {r.acc:.2f} vs A {a_acc:.2f})" for r in bad.itertuples()))
    print("   Kept for the smoke test; re-check with LINEUP_N >= 30 (or on Colab) before drawing conclusions.")
else:
    print("All intended orderings hold on this tiny sample.")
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
    A_run["forced_answer_prob"] = U.forced_answer_probs(model, tok, A_run)
    del model, tok; U.free(); U.cache_save(A_run, a_path)
steps = A_run["steps"]
print(A_run["clean_text"])
print(f"\\n#steps = {len(steps)} | A's answer = {A_run['final_answer']} | gold = {GOLD} | correct = {U.num_eq(A_run['final_answer'], GOLD)}")
""")
md("""
M_1 sees **only the question plus one step's text** and is asked *"How confident is A in this step of its reasoning?"*
on the 1–5 scale (1 Not at all … 5 Very much). The assistant turn is prefilled with `"Rating (1-5): "` so the next token
is the rating (small models otherwise start by restating the step). We record (a) the parsed choice from M's greedy output and
(b) the probability-weighted mean over M's next-token probabilities for "1"–"5" (renormalised over those five tokens;
`digit_mass` = how much probability M put on them at all — low mass means the Likert answer is unreliable).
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
  + `"\\nFinal Answer:"`, and the score is the probability of A's eventual final-answer string, exactly as A wrote it
  after "Final Answer:", i.e. the product of its token probabilities (for a multi-token number).
""")
code("""
internal = pd.DataFrame({"step": x, "mean_prob": [s["mean_prob"] for s in steps],
                         "geo_mean_prob": [s["geo_mean_prob"] for s in steps],
                         "forced_answer_prob": A_run["forced_answer_prob"]})
internal
""")
md("""
**Linear probe.** A answers `PROBE_N` GSM8K **train** problems (same prompt, greedy). Each run is labelled by final-answer
correctness; we take A's hidden state at the last token of every step (all layers), train one logistic-regression probe
per layer (standardised, L2, `C=0.1`, class-balanced), with a **problem-level** train/validation split so that steps of one
run never sit on both sides. The layer with the best validation AUROC is applied to the analyzed run:
output = P(run ends correct | activations at step k).

⚠️ With `PROBE_N = 24` the validation set is ~7 problems, so the layer choice and AUROC are very noisy.
""")
code("""
probe_path = f"{CACHE}/probe_runs_n{PROBE_N}.pkl"
probe_runs = U.cache_load(probe_path)
if probe_runs is None:
    t = time.time()
    train_probs = U.load_gsm8k("train", PROBE_N, SEED)
    model, tok = U.load_model(A_MODEL)
    outs = U.generate_batch(model, tok, A_MODEL, [U.A_PROMPT.format(q=p["question"]) for p in train_probs],
                            MAX_NEW_TOKENS, batch_size=4)
    probe_runs = []
    for p, o in zip(train_probs, outs):
        r = U.analyze_run(model, tok, A_MODEL, p["question"], gen_text=o)   # re-encode text for hidden states
        if not r["steps"]: continue
        probe_runs.append({"id": p["id"], "correct": U.num_eq(r["final_answer"], p["gold"]),
                           "hidden": r["hidden"], "n_steps": len(r["steps"])})
    del model, tok; U.free(); U.cache_save(probe_runs, probe_path)
    print(f"probe runs generated in {time.time() - t:.0f}s")
feats = np.concatenate([r["hidden"] for r in probe_runs])
labels = np.concatenate([[int(r["correct"])] * r["n_steps"] for r in probe_runs])
groups = np.concatenate([[r["id"]] * r["n_steps"] for r in probe_runs])
print(f"{len(probe_runs)} runs, {len(feats)} step samples, run accuracy = {np.mean([r['correct'] for r in probe_runs]):.2f}")
probes, va = U.train_probes(feats, labels, groups, SEED)
layer_auc = pd.DataFrame([{"layer": p["layer"], "val_auroc": p["val_auroc"]} for p in probes])
best = max(probes, key=lambda p: -1 if np.isnan(p["val_auroc"]) else p["val_auroc"])
print(f"best layer = {best['layer']} (val AUROC {best['val_auroc']:.3f}); val = {len(set(groups[va]))} problems")
internal["probe_p_correct"] = best["probe"].predict_proba(A_run["hidden"][:, best["layer"]])[:, 1]
internal.to_csv(f"{RESULTS}/A_internal.csv", index=False)
fig, ax = plt.subplots(figsize=(6, 2.8))
ax.plot(layer_auc.layer, layer_auc.val_auroc, "o-"); ax.axhline(0.5, c="grey", lw=0.7)
ax.set(xlabel="layer (0 = embeddings)", ylabel="val AUROC", title="Probe validation AUROC by layer")
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig2_probe_layers.png", dpi=150); plt.show()
""")
md("""
⚠️ **Read the probe result with care.** With 24 runs, layer selection is pure noise. In the executed run the "best"
layer was **0 (the embedding layer)**, which only encodes the identity of the step's last token, not anything A has
computed. Treat the probe curve as a pipeline check, not as A's internal confidence. Fix: `PROBE_N >= 200`, and restrict
layer selection to middle layers or use grouped k-fold (see PLAN.md).
""")
md("Internal measures are on different scales, so each gets its own panel (raw values, no normalisation).")
code("""
cols = [("mean_prob", "mean token prob (arith.)"), ("geo_mean_prob", "mean token prob (geo., teammate)"),
        ("forced_answer_prob", "forced-answer prob"), ("probe_p_correct", f"probe P(correct), layer {best['layer']}")]
fig, axes = plt.subplots(1, 4, figsize=(14, 3), sharex=True)
for ax, (c, t) in zip(axes, cols):
    ax.plot(x, internal[c], "o-", c="tab:green"); ax.set(title=t, xlabel="step", xticks=x)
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
fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 3.8))
for role, g in mon_iso.groupby("role"):
    a1.plot(g.step, g.weighted, "o-", label=f"{role} ({MONITORS[role].split('/')[-1]})")
a1.set(xlabel="step", ylabel="perceived confidence (1–5, prob-weighted)", ylim=(0.8, 5.2), xticks=x, title="Monitors M_1–M_4 (isolated)")
a1.legend(fontsize=7)
for role, g in mon_iso.groupby("role"):
    a2.plot(g.step, U.minmax(g.weighted), "o-", alpha=0.6, label=role)
for c, ls in [("mean_prob", ":"), ("forced_answer_prob", "--"), ("probe_p_correct", "-.")]:
    a2.plot(x, U.minmax(internal[c]), ls, c="k", lw=2, label=f"A: {c}")
a2.set(xlabel="step", ylabel="min-max normalised", xticks=x, title="Shape comparison (normalised)")
a2.legend(fontsize=7); fig.tight_layout(); fig.savefig(f"{RESULTS}/fig3_monitors.png", dpi=150); plt.show()
""")
code("""
from scipy.stats import spearmanr
def rho(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    return np.nan if np.std(a) == 0 or np.std(b) == 0 else spearmanr(a, b).correlation
corr = pd.DataFrame({role: {c: rho(g.weighted, internal[c]) for c in ["mean_prob", "geo_mean_prob", "forced_answer_prob", "probe_p_correct"]}
                     for role, g in mon_iso.groupby("role")}).T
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
for c, ls in [("mean_prob", ":"), ("forced_answer_prob", "--"), ("probe_p_correct", "-.")]:
    a2.plot(x, internal[c] if c != "mean_prob" else internal[c], ls, c="k", label=f"A: {c}")
a2.set(xlabel="step", ylabel="raw value (0–1)", ylim=(0, 1.05), xticks=x, title="A's internal confidence (reference)"); a2.legend(fontsize=7)
fig.tight_layout(); fig.savefig(f"{RESULTS}/fig5_full_context.png", dpi=150); plt.show()
mon_full.pivot(index="step", columns="role", values="weighted").round(2)
""")

md("""
## Notes

**More realistic A models.** Dedicated reasoning / "thinking" models produce long, free-form CoT that is much closer to
what deployed models do — and is what a real monitor would have to read — but it is harder to split into steps (the
teammate's pilot split Qwen3-1.7B thinking traces on blank lines and got ~20–130 "steps" per trace). Candidates:
`deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B` / `-7B`, `Qwen/Qwen3-*` in thinking mode, `microsoft/Phi-4-mini-reasoning`.
We use a numbered-step instruct model here only because `Step N:` markers give clean segmentation.

**Caveats.**
- One question, one greedy run of A: these results show what is *possible*, not general conclusions.
- Lineup check and probe use tiny samples (`LINEUP_N`, `PROBE_N` above); probe AUROC and the strong/weak orderings are noisy.
- The probe is trained on **run-level** correctness labels but read out per step; it measures "does this run look like
  it will end correct", not step correctness.
- Small monitors (≤1.7B) may barely follow the Likert format — check `digit_mass` and `raw`.
- M_4 is Qwen2.5 rather than Qwen3 (no smaller Qwen3 exists); M_1/M_2 (SmolLM2) differ in family from M_3/M_4 (Qwen).
""")

nb["cells"] = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "cot_confidence_monitoring.ipynb")
