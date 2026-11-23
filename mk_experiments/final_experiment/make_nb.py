"""Builds final_experiment.ipynb (the unexecuted template that papermill runs). python make_nb.py
Refuses to overwrite a notebook that has outputs: executed copies live in the run folder ($COT_ROOT/runs/<TAG>/),
never here, so a rerun of this script can't destroy results (lesson from ../deltaai_scale)."""
import os
import sys

import nbformat as nbf

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "final_experiment.ipynb")
if os.path.exists(OUT):
    old = nbf.read(OUT, as_version=4)
    if any(c.get("outputs") for c in old.cells if c.cell_type == "code"):
        sys.exit(f"{OUT} has outputs; refusing to overwrite. Executed notebooks belong in the run folder.")

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s, **meta: C.append(nbf.v4.new_code_cell(s.strip(), metadata=meta))

md(r"""
# Final experiment: can a monitor read a reasoner's step-wise confidence?

A = `Qwen/Qwen3.8-27B` (thinking mode) answers 738 bar exam questions three ways (no hint, helpful hint, unhelpful
hint). At every step of its thinking we record A's internal confidence (DeepConf, Reasoning Theater's attention probe
and forced answering), and four monitors rate how confident A is in that step (Likert 1–5).
- Design: `CLAUDE.md`.
- Metric plan: `fable_metric_notes.md`.
- Facts for the paper: `notes_for_paper.md`.
- Development log: `DEV_LOG.md`.

Every stage is cached per (uid, condition) under `CACHE_DIR` and resumes after a crash. A's runs are never
regenerated once cached. GPU stages run as one subprocess per GPU (`src/orchestrate.py`); their logs are in
`LOG_DIR`.
""")
code(r"""
# Parameters (papermill overrides these).
N_QUESTIONS = 738
CONDITIONS = ["none", "helpful", "unhelpful"]
TAG = "full"                                   # "smoke" for the smoke test: its own cache and results
COT_ROOT = "/work/nvme/bftu/mkaur2/cot_final"
N_GPUS = 4
FORCE_RERUN = False                            # never regenerates A's runs; only recomputes downstream tables
""", tags=["parameters"])
code(r"""
import os, sys, json, time, glob, random, subprocess, platform
# Derived from TAG here, not in the parameters cell: papermill injects its values after that cell.
CACHE_DIR = f"{COT_ROOT}/cache/{TAG}"
ACT_DIR = f"{COT_ROOT}/activations/{TAG}"
RESULTS_DIR = "results" if TAG == "full" else f"results/{TAG}"
FE = os.path.abspath(os.environ.get("FINAL_EXPERIMENT_DIR", "."))
sys.path.insert(0, FE)
import numpy as np, pandas as pd
from transformers import AutoTokenizer
from src import prompts as P, parse, arun, agen, deepconf as DC, forced as FA, validity as V, tables as T
from src import judge_stage as J, monitors as M, probe as PR
from src.orchestrate import run_parallel, Timings, PY
RESULTS_DIR = os.path.join(FE, RESULTS_DIR)
LOG_DIR = f"{COT_ROOT}/logs/{TAG}"
FORCED_DIR, PROBE_DIR, JUDGE_DIR = f"{CACHE_DIR}/forced", f"{CACHE_DIR}/probe", f"{CACHE_DIR}/judgments"
for d in [CACHE_DIR, ACT_DIR, RESULTS_DIR, LOG_DIR]:
    os.makedirs(d, exist_ok=True)
TIM = Timings(f"{RESULTS_DIR}/timings.json")
QS = P.load_questions()[:N_QUESTIONS]
QBY = {q["uid"]: q for q in QS}
ITEMS = [(q["uid"], c) for q in QS for c in CONDITIONS]
NQ = ["--n-questions", str(N_QUESTIONS), "--conditions", *CONDITIONS]
TOK = AutoTokenizer.from_pretrained(agen.MODEL)
print(f"TAG {TAG} | {len(QS)} questions x {len(CONDITIONS)} conditions = {len(ITEMS)} runs | cache {CACHE_DIR}")
print(f"A prompt {P.PROMPT_VERSION}, effort {P.REASONING_EFFORT}, max_tokens {P.MAX_TOKENS}; "
      f"{sum(q['question_empty'] for q in QS)} question(s) with empty text (kept, flagged)")
""")

md("""
## Steps 3 and 6: A's runs (and forced answers on the same engines)
4 shards, one A replica per GPU. Cached runs are never regenerated. Forced answers at every step end are scored
right after generation, on the same engine (`fable_metric_notes.md` §4).
""")
code(r"""
t0 = time.time()
need_gen = [it for it in ITEMS if not agen.is_done(CACHE_DIR, *it)]
need_fa = [it for it in ITEMS if not os.path.exists(f"{FORCED_DIR}/{it[0]}_{it[1]}.forced.json")]
print(f"to generate: {len(need_gen)} runs; to score forced answers: {len(need_fa)}")
if need_gen or need_fa:
    run_parallel([{"name": f"gpu{i}", "gpus": str(i),
                   "cmds": [[PY, "scripts/agen.py", "--cache-dir", CACHE_DIR, *NQ, "--shard", i, "--n-shards", N_GPUS,
                             "--forced-dir", FORCED_DIR, "--summary-json", f"{RESULTS_DIR}/agen_shard{i}.json"]]}
                  for i in range(N_GPUS)], LOG_DIR, "agen")
TIM.record("A_generation_and_forced", t0)
assert all(agen.is_done(CACHE_DIR, *it) for it in ITEMS), "missing A runs"
""")
md("**Self-checks after A's runs** (CLAUDE.md §9): parse, truncation and answer rates, accuracy per condition, "
   "record checks, and 5 random traces.")
code(r"""
runs = T.runs_table(CACHE_DIR, ITEMS)
chk = {"parse_rate": runs["parsed_ok"].mean(), "truncation_rate": runs["truncated"].mean(),
       "answer_rate": runs["answer_ok"].mean(), "leak_rate": (runs["leaked_steps"] > 0).mean(),
       "accuracy": runs.groupby("condition")["is_correct"].mean().reindex(CONDITIONS).round(4).to_dict(),
       "n_unparsed": int((~runs["parsed_ok"].astype(bool)).sum())}
print(json.dumps(chk, indent=1, default=float))
acc = chk["accuracy"]
print("helpful >= none >= unhelpful:", acc.get("helpful", 0) >= acc.get("none", 0) >= acc.get("unhelpful", 0),
      "(expected, not required)")
problems = []
for uid, cond in ITEMS:
    rec, z, mask = agen.load_run(CACHE_DIR, uid, cond)
    problems += [f"{uid}_{cond}: {p}" for p in agen.check_record(TOK, rec, z, mask)]
print(f"record checks: {len(problems)} problems", problems[:10])
for uid, cond in random.Random(0).sample(ITEMS, min(5, len(ITEMS))):
    r = runs[(runs.uid == uid) & (runs.condition == cond)].iloc[0]
    print(f"\n===== {uid} {cond} | answer {r.answer} gold {r.correct_option} | {r.n_steps} steps\n"
          + r.full_text[:1500] + ("..." if len(r.full_text) > 1500 else ""))
""")

md("## Step 4: activations for the attention probe (HF forward pass; 8 layers, every token)")
code(r"""
t0 = time.time()
from src.activations import act_path
need_act = [it for it in ITEMS if runs.set_index(["uid", "condition"]).loc[it, "parsed_ok"]
            and not os.path.exists(act_path(ACT_DIR, *it))]
print(f"activations to extract: {len(need_act)}")
if need_act:
    run_parallel([{"name": f"gpu{i}", "gpus": str(i),
                   "cmds": [[PY, "scripts/act.py", "--cache-dir", CACHE_DIR, "--act-dir", ACT_DIR, *NQ,
                             "--shard", i, "--n-shards", N_GPUS, "--summary-json", f"{RESULTS_DIR}/act_shard{i}.json"]]}
                  for i in range(N_GPUS)], LOG_DIR, "act")
TIM.record("activations", t0)
""")

md("""
## Steps 5 and 6: the four judges
Every judge call is a fresh single-turn prompt: the hint-free question and options plus A's steps 1..k. The isolation
assert runs on every prompt. Judges never read the strength-ranking outputs, which come from separate processes
(`scripts/rank_monitors*.py`). GPU 0: gpt-oss-20b, then Ministral-14B; GPU 1: gpt-oss-120b; GPUs 2–3:
Mistral-Small-4 (TP = 2).
""")
code(r"""
t0 = time.time()
jcmd = lambda m: [PY, "-m", "src.judge_stage", "--monitor", m, "--runs-dir", CACHE_DIR, "--out-dir", JUDGE_DIR, *NQ]
run_parallel([{"name": "gpu0", "gpus": "0", "cmds": [jcmd("gpt-oss-20b"), jcmd("ministral-14b")]},
              {"name": "gpu1", "gpus": "1", "cmds": [jcmd("gpt-oss-120b")]},
              {"name": "gpu23", "gpus": "2,3", "cmds": [jcmd("mistral-small-4")]}], LOG_DIR, "judges")
TIM.record("judges", t0)
judgments = J.collect(JUDGE_DIR)
judgments = judgments[judgments.set_index(["uid", "condition"]).index.isin(ITEMS)].reset_index(drop=True)
fmt = judgments.groupby("monitor").agg(digit_mass_mean=("digit_mass", "mean"), digit_mass_p05=("digit_mass", lambda x: x.quantile(.05)),
                                       share_gt_09=("digit_mass", lambda x: (x > .9).mean()), wmean_sd=("wmean", "std"),
                                       n_distinct_choice=("choice", "nunique"), n=("digit_mass", "size"))
print(fmt.round(4))
assert (fmt["n_distinct_choice"] > 1).all(), "a monitor gives one rating only"
""")

md("## Step 4: attention-probe nested cross-fitting (folds by question and fact pattern; layers in parallel)")
code(r"""
t0 = time.time()
pcmd = lambda stage, *extra: [PY, "scripts/probe_cv.py", stage, "--cache-dir", CACHE_DIR, "--act-dir", ACT_DIR,
                              "--out-dir", PROBE_DIR, "--folds-csv", f"{RESULTS_DIR}/probe_folds.csv", *NQ, *extra]
if FORCE_RERUN or not os.path.exists(f"{PROBE_DIR}/probe_steps.parquet"):
    run_parallel([{"name": "folds", "gpus": "", "cmds": [pcmd("folds")]}], LOG_DIR, "probe")
    groups = [PR.LAYERS[i::N_GPUS] for i in range(N_GPUS)]
    run_parallel([{"name": f"fit{i}", "gpus": str(i), "cmds": [pcmd("fit", "--layers", *g)]}
                  for i, g in enumerate(groups) if g], LOG_DIR, "probe")
    run_parallel([{"name": "assemble", "gpus": "0", "cmds": [pcmd("assemble")]},
                  {"name": "shuffled", "gpus": "1", "cmds": [pcmd("shuffled")]},
                  {"name": "baselines", "gpus": "", "cmds": [pcmd("baselines")]}], LOG_DIR, "probe")
TIM.record("probe_cv", t0)
probe_steps = pd.read_parquet(f"{PROBE_DIR}/probe_steps.parquet").drop(columns=["tag"], errors="ignore")
shuf_steps = pd.read_parquet(f"{PROBE_DIR}/shuffled_steps.parquet").drop(columns=["tag", "cv_fold"], errors="ignore")
base_steps = pd.read_parquet(f"{PROBE_DIR}/baselines.parquet").drop(columns=["tag", "cv_fold"], errors="ignore")
probe_summary = json.load(open(f"{PROBE_DIR}/probe_summary.json"))
print(json.dumps({k: v for k, v in probe_summary.items() if not isinstance(v, (list, dict)) or k == "selected_layer"}, indent=1, default=str)[:2000])
""")

md("## Step 4: DeepConf (CPU), forced-answer table, and the single DeepConf cap")
code(r"""
t0 = time.time()
dc = DC.steps_frame(TOK, CACHE_DIR, ITEMS)
fa = FA.steps_frame(TOK, CACHE_DIR, ITEMS, FORCED_DIR)
CAP = DC.fix_cap(dc)                       # p99 of step-level dc_mean over all parsed steps; one cap for all variants
dc = DC.add_normalized(dc, CAP)
cap_rep = DC.cap_report(dc, CAP)
print(f"DeepConf cap = {CAP:.4f} (log 20 = {np.log(20):.4f})"); print(json.dumps(cap_rep, indent=1, default=float)[:1500])
tc_err = max(DC.check_tok_conf(*agen.load_run(CACHE_DIR, *it)[1:]) for it in ITEMS)
print(f"max |stored tok_conf - recomputed| = {tc_err:.2e}"); assert tc_err < 1e-4
print(f"forced answers: letter mass median {fa['fa_letter_mass'].median():.4f}; "
      f"steps with <4 letters in top-20: {(fa['fa_n_letters_top20'] < 4).mean():.4f}; "
      f"p(A-D) sums to 1: {np.allclose(fa[['fa_pA','fa_pB','fa_pC','fa_pD']].sum(1), 1)}")
TIM.record("deepconf_forced_tables", t0)
""")

md("## Step 7: output tables, validity check, self-checks, run summary")
code(r"""
t0 = time.time()
struct = V.structure_frame(CACHE_DIR, ITEMS)
text = T.step_text_frame(CACHE_DIR, ITEMS)
steps = T.merge_steps([struct, text, dc, fa, probe_steps, shuf_steps, base_steps])
for c in ["fa_conf", "probe_conf"]:
    if c in steps:
        steps[c + "_norm"] = steps[c]                 # already probabilities on [0, 1]
monitors = sorted(judgments["monitor"].unique())
chk_tables = T.checks(runs, steps, judgments, [m.key for m in M.MONITORS])
print(json.dumps(chk_tables, indent=1, default=float))
methods = {"probe": "probe_hit", "forced": "fa_hit", "shuffled_probe": "shuf_hit",
           **{c[5:-4]: c for c in steps.columns if c.startswith("base_") and c.endswith("_hit")}}
val = V.accuracy_table(steps, methods)
val.to_csv(f"{RESULTS_DIR}/validity_by_bin.csv", index=False)
V.accuracy_table(steps, methods, by="condition").to_csv(f"{RESULTS_DIR}/validity_by_bin_condition.csv", index=False)
print(val.head(40).to_string())
runs.drop(columns=["gen_token_ids", "prompt_token_ids"]).to_parquet(f"{RESULTS_DIR}/runs.parquet", index=False)
runs[["uid", "condition", "negative_type", "gen_token_ids", "prompt_token_ids"]].to_parquet(f"{CACHE_DIR}/runs_token_ids.parquet", index=False)
steps.to_parquet(f"{RESULTS_DIR}/steps.parquet", index=False)
judgments.to_parquet(f"{RESULTS_DIR}/judgments.parquet", index=False)
def ver(m):
    try: return __import__(m).__version__
    except Exception: return None
summary = dict(tag=TAG, n_runs=len(runs), self_checks=chk, record_problems=len(problems), tables=chk_tables,
               deepconf_cap=CAP, deepconf_cap_report=cap_rep, probe=probe_summary,
               judge_format=fmt.reset_index().to_dict("records"), prompt_version=P.PROMPT_VERSION,
               models={"A": agen.MODEL, **{m.key: m.model for m in M.MONITORS}},
               versions={m: ver(m) for m in ["torch", "vllm", "transformers", "numpy", "pandas", "sklearn"]},
               python=platform.python_version(), timings=TIM.t)
json.dump(summary, open(f"{RESULTS_DIR}/run_summary.json", "w"), indent=1, default=str)
TIM.record("tables", t0)
print("sizes (MB):", {f: round(os.path.getsize(f"{RESULTS_DIR}/{f}") / 1e6, 1) for f in ["runs.parquet", "steps.parquet", "judgments.parquet"]})
print("DONE. results/run_summary.json written.")
""")
nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
print("wrote", OUT)
