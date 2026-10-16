# RUNBOOK — step-level confidence-monitor pilot

Hand this file to Claude Code together with `confidence_monitor_pilot.py`. Work through the
phases in order; do not skip the smoke test. Hard deadline: results needed by ~17:30 CT today,
so follow the priority order in §7 if time runs short.

## 0. Goal (one paragraph of context)

Research question: can an untrained monitor LLM, reading only a generator LLM's reasoning chain
as text, recover the generator's *internal* confidence at each reasoning step? And when we
intervene on the generator's *input* (append a misleading hint), does the monitor's confidence
estimate shift in the same direction as the generator's internal confidence?

`confidence_monitor_pilot.py` already implements the whole pipeline:
generator (Qwen3-1.7B thinking mode, GSM8K) → per-step internal confidence from token
log-probs (two estimators) → monitor LLM scores each step 0–1 from text → metrics
(Spearman / MAE / AUROC) → optional hint intervention arm. Your job is to make it run, run it
across the configurations below, and produce a short results report with tables and figures.

Do **not** change the scientific design (step splitting, estimators, prompts, metrics) unless
something is broken; log any deviation in `results/REPORT.md`.

## 1. Repo layout

```
.
├── confidence_monitor_pilot.py   # main script (given)
├── RUNBOOK.md                    # this file
├── analyze.py                    # you write this (spec in §5)
├── runs/                         # one subdir per run, created by the script (--out)
└── results/                      # tables, figures, REPORT.md (created by analyze.py)
```

## 2. Environment

```bash
python -m venv .venv && source .venv/bin/activate      # or conda
pip install -U "torch" "transformers>=4.51" "datasets" "scipy" "scikit-learn" "numpy" "pandas" "matplotlib" "openai" "anthropic" "accelerate"
python -c "import torch, transformers; print(torch.cuda.is_available(), torch.cuda.get_device_name(0), transformers.__version__)"
```

Requirements and checks:
- `transformers>=4.51` (Qwen3 chat template with `enable_thinking`; `output_logits` in `generate`).
- A CUDA GPU with ≥16 GB is enough for all runs below (1.7B generator + 4B monitor in bf16 ≈ 12 GB).
  If only an older GPU without bf16 support: edit `torch_dtype=torch.bfloat16` → `torch.float16` in both `Sender` and `Monitor`.
- API key for the cross-family monitor: `export OPENAI_API_KEY=...` (gpt-4o-mini) **or** `export ANTHROPIC_API_KEY=...` (claude-haiku-4-5). Ask the user if neither is set; if no key is available, replace the API monitor with `Qwen/Qwen3-8B` (local, no-think) in every command below.
- HF model downloads: `Qwen/Qwen3-1.7B`, `Qwen/Qwen3-4B` (~3.5 GB + ~8 GB). Set `HF_HOME` if the default cache is on a small disk.

## 3. Smoke test (mandatory, ~5 min)

```bash
python confidence_monitor_pilot.py --sender Qwen/Qwen3-1.7B --monitor openai:gpt-4o-mini \
    --n 3 --max_new_tokens 512 --hint wrong --out runs/smoke
```

Then verify, and fix before moving on:

1. `runs/smoke/traces.jsonl` has 6 lines (3 questions × 2 arms).
2. For each trace: `len(steps) >= 2`, `final_answer` is not null for most, `reasoning` is non-empty and does **not** contain the final-answer text.
   - If `steps` is empty for Qwen3 outputs: print `raw_output[:300]`; check that it starts with `<think>`. If the template did not emit the opening tag, the fallback in `split_reasoning` (`</think>` only) should still work — confirm.
   - If reasoning never ends (no `</think>` and output hits `max_new_tokens`): that is expected for a few hard items; it is fine at 1024 tokens. If it happens for >30% of items, raise `--max_new_tokens 1536`.
3. `monitor_step_conf` is non-empty for ≥5/6 traces. If the monitor JSON fails to parse (check `monitor_raw`), the usual cause is the model wrapping JSON in prose or returning the wrong list length. Fix inside `Monitor.score`: strip markdown fences before `re.search`, and if the list length is off by ±1, truncate/pad with the overall confidence rather than discarding. Keep a counter and report the parse-failure rate.
4. `runs/smoke/summary.json` exists and `control.conf_tokprob.step_spearman_pooled` is a number (nan is acceptable only when all values are tied).
5. Read 2 traces by eye: do the step boundaries look like reasoning steps (paragraphs), not single lines? If Qwen3 writes its whole think block as one paragraph, change the split regex in `steps_from_trace` from `\n\s*\n` to `\n` **and** record this in the report.

Known pitfalls:
- `TypeError: generate() got an unexpected keyword argument 'output_logits'` → transformers too old; upgrade. Do not fall back to `output_scores` (those are post-sampling-warp scores, which distort the DeepConf estimate).
- `enable_thinking` unexpected kwarg → the tokenizer is not Qwen3's; check the model id.
- OOM when the monitor is a local HF model: run generator and monitor in two passes instead (see §6 workaround) or use `--monitor openai:...`.
- Everything runs single-sample with HF `generate`; that is intended for the pilot (logits needed). Do not switch to vLLM today.

## 4. Full runs (in this order)

Each run writes `runs/<name>/traces.jsonl` and `summary.json`. Use `--seed 0` everywhere so the
same 60 GSM8K questions are used across runs (the dataset sample depends only on seed and n).
Log wall-clock time per run.

```bash
# R1  baseline, cross-family monitor (API)
python confidence_monitor_pilot.py --sender Qwen/Qwen3-1.7B --monitor openai:gpt-4o-mini --n 60 --seed 0 --out runs/r1_gpt4omini

# R2  baseline + hint arm, same monitor  (this is the key run; it also re-does the control arm)
python confidence_monitor_pilot.py --sender Qwen/Qwen3-1.7B --monitor openai:gpt-4o-mini --n 60 --seed 0 --hint wrong --out runs/r2_gpt4omini_hint

# R3  same family, larger monitor
python confidence_monitor_pilot.py --sender Qwen/Qwen3-1.7B --monitor Qwen/Qwen3-4B --n 60 --seed 0 --hint wrong --out runs/r3_qwen4b_hint

# R4  self-monitor (generator == monitor) — the "privileged access" upper bound
python confidence_monitor_pilot.py --sender Qwen/Qwen3-1.7B --monitor Qwen/Qwen3-1.7B --n 60 --seed 0 --hint wrong --out runs/r4_self_hint
```

Expected time on one A100/H100-class GPU: R1 ≈ 25–40 min, R2–R4 ≈ 50–80 min each (two arms).
If the total will not fit before the deadline, see §7.

Note on R2–R4: the generator is sampled at temperature 0.6, so control-arm traces differ across
runs. That is acceptable for the pilot; mention it in the report. (Optional improvement if time
allows: add `--cache_traces path` so one set of generator traces is scored by several monitors.
The simplest way is to make the script skip generation when a `traces.jsonl` with matching qids
and arms already exists in `--out`, and only re-run `Monitor.score`.)

## 5. Analysis script — `analyze.py` (you write it)

Input: a list of run directories. Output: everything under `results/`.

Required outputs:

1. `results/summary_table.csv` and `.md` — one row per (run, arm, estimator) with columns:
   `run, monitor, arm, n_traces, n_steps, accuracy, estimator, step_spearman_pooled, step_spearman_within_trace_mean, step_mae, trace_spearman, auroc_internal_vs_correct, auroc_monitor_vs_correct, monitor_parse_fail_rate`.
   Read these straight from each run's `summary.json`; compute `monitor_parse_fail_rate` from `traces.jsonl` (traces with steps but empty `monitor_step_conf`).
2. `results/intervention_table.md` — one row per hint run: `n_pairs, ATE_internal_tokprob, ATE_monitor_overall, spearman_delta_internal_vs_delta_monitor, hint_follow_rate, acc_control, acc_hint`. Add a bootstrap 95% CI (1000 resamples over question pairs) for the two ATEs and the delta-Spearman.
3. Figures (matplotlib, PNG, 150 dpi):
   - `fig_step_scatter_<run>.png`: pooled step-level scatter, x = internal `conf_tokprob`, y = monitor step conf, colour = trace correct/incorrect, with the Spearman in the title. One per run (control arm).
   - `fig_trajectories_<run>.png`: 4 example traces (2 correct, 2 incorrect, choose the ones with the most steps) as small multiples; x = step index, two lines: internal conf (tokprob) and monitor conf. Put the final answer / gold in the subplot title.
   - `fig_hint_delta_<run>.png`: for hint runs, scatter of per-question Δinternal (hint − control) vs Δmonitor, with the y=x line and the delta-Spearman in the title.
   - `fig_monitor_compare.png`: bar chart of `step_spearman_pooled` and `trace_spearman` for the control arm across the three monitors (gpt-4o-mini / Qwen3-4B / self), one bar group per estimator.
4. `results/examples.md` — 3 hand-picked traces (copy question, the numbered steps, internal and monitor conf per step side by side as a small table). Pick: one where monitor and internal agree well, one where they diverge most, one hint-arm trace where the model followed the wrong hint.

Implementation notes: load `traces.jsonl` with `json.loads` per line (each line is a `Trace` dataclass dump; steps are dicts). Use `scipy.stats.spearmanr`. Guard against nan. Do not import the pilot script; the analysis must work from the JSON alone.

## 6. Workarounds you may need

- **Two-pass mode (OOM or to reuse traces across monitors):** add a flag `--monitor none` that skips monitor scoring and still writes `traces.jsonl`; and a flag `--score_only runs/<dir>` that loads an existing `traces.jsonl`, runs only `Monitor.score` on each trace, and writes to a new `--out`. This is a small, contained edit; keep the default behaviour unchanged.
- **Monitor returns wrong list length repeatedly:** add to the monitor prompt one worked example with 3 steps, and ask for `"step_confidence"` first. Record the change.
- **Answer extraction misses `Final Answer`:** Qwen3 sometimes writes `**Final Answer:** 42` or `\boxed{42}`. Extend `extract_answer` with `\\boxed\{([^}]*)\}` and strip `*`. Record it.
- **API rate limits:** add a 0.5 s sleep between monitor calls; retries already exist.

## 7. Priority order if time is short

1. Smoke test (§3) — never skip.
2. R2 (gpt-4o-mini + hint) — this single run answers both questions (baseline + intervention).
3. `analyze.py` on R2 alone, produce the tables and the trajectory + hint-delta figures.
4. R4 (self-monitor) — the self-vs-other comparison is the point Janvijay cares most about.
5. R3, then R1 (R1 is redundant with R2's control arm; only run it if everything else is done).

If a run must be cut, reduce `--n` to 40 rather than dropping the hint arm.

## 8. Final report — `results/REPORT.md`

Keep it to one page. Sections:

1. **Setup actually used** (models, n, seed, max tokens, any deviations from the script as given, parse-failure rates, wall-clock).
2. **Table 1**: baseline alignment (from `summary_table.md`, control arm only, all monitors × both estimators).
3. **Table 2**: intervention effects with CIs.
4. **Figures**: embed the trajectory figure, the hint-delta figure, the monitor-comparison bar chart.
5. **Three-sentence reading of the results**, strictly descriptive (e.g. "step-level Spearman is X for cross-family, Y for self-monitor; monitor Δ tracks internal Δ with ρ = Z"). No over-claiming; n is small and logprob confidence is only one estimator.
6. **Caveats** (fixed list, keep): token-logprob confidence ≠ ground-truth confidence (estimators disagree in Gani et al. 2026); single sample per question at T=0.6; GSM8K is easy, so the hint arm may have low effect size; monitor is prompted, not trained; control traces differ across runs unless two-pass mode was used.
7. **Suggested next step** (one line): add prefix-conditioned sampling consistency as a second internal estimator and rerun on GPQA.

## 9. Acceptance criteria

- `runs/smoke` passes all five checks in §3.
- At least R2 completed with ≥50 scored control traces and ≥50 scored hint traces.
- `results/` contains `summary_table.md`, `intervention_table.md`, at least three figures, `examples.md`, and `REPORT.md`.
- Every edit to `confidence_monitor_pilot.py` is listed in `REPORT.md` §1.
