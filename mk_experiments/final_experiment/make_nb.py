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
and forced answering), and four monitors rate how confident A is in that step (Likert 1–5). Design: `CLAUDE.md`;
facts for the paper: `notes_for_paper.md`; development log: `DEV_LOG.md`.

Every stage is cached per (uid, condition) under `CACHE_DIR` and resumes after a crash. A's runs are never
regenerated once cached.
""")
code(r"""
# Parameters (papermill overrides these).
N_QUESTIONS = 738
CONDITIONS = ["none", "helpful", "unhelpful"]
TAG = "full"                                   # "smoke" for the smoke test: its own cache and results
COT_ROOT = "/work/nvme/bftu/mkaur2/cot_final"
CACHE_DIR = f"{COT_ROOT}/cache/{TAG}"
ACT_DIR = f"{COT_ROOT}/activations/{TAG}"
RESULTS_DIR = "results"
N_GPUS = 4
FORCE_RERUN = False                            # never regenerates A's runs; only recomputes downstream stages
""", tags=["parameters"])
code(r"""
import os, sys, json, time
sys.path.insert(0, os.path.abspath(os.environ.get("FINAL_EXPERIMENT_DIR", ".")))
from src import prompts as P, parse, arun
os.makedirs(CACHE_DIR, exist_ok=True); os.makedirs(RESULTS_DIR, exist_ok=True)
print("TAG", TAG, "| N_QUESTIONS", N_QUESTIONS, "| CONDITIONS", CONDITIONS, "| CACHE_DIR", CACHE_DIR)
""")
md("## Step 3: dataset and A's runs")
code(r"""
QS = P.load_questions()[:N_QUESTIONS]
print(len(QS), "questions;", sum(q["question_empty"] for q in QS), "with empty question text (kept, flagged)")
print("A prompt version:", P.PROMPT_VERSION, "| effort", P.REASONING_EFFORT, "| max_tokens", P.MAX_TOKENS)
""")
md("## Step 4: DeepConf and Reasoning Theater metrics\n\n_Built after the Fable plan is approved (check-in 2)._")
md("## Step 5: the four judges and the strength ranking\n\n_To be built._")
md("## Step 6: main experiment\n\n_Run by `run.slurm` (papermill)._")
md("## Step 7: output tables\n\n_To be built._")
nb.cells = C
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, OUT)
print("wrote", OUT)
