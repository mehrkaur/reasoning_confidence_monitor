# Step-level confidence-monitor pilot — results (2026-10-16, final for today)

## 1. Setup actually used
- **Generator:** Qwen/Qwen3-1.7B, thinking mode, T=0.6, top-p 0.95, GSM8K test, **n=60, seed=0**, wrong-hint arm on.
- **max_new_tokens = 4096** for the main runs.
  - At 1024, 66% of traces were truncated; at 1536, 30% of control and 100% of hint traces were.
  - At 4096, 6.7% of control and **77% of hint** traces are still truncated. With the wrong hint the model keeps re-verifying its answer against the "tutor's" answer and rarely closes `</think>`.
- **Monitors** (all local, no-think, greedy). Neither OPENAI_API_KEY nor ANTHROPIC_API_KEY was set; the user chose the §2 fallback, so **Qwen3-8B replaces gpt-4o-mini**.
  - **R2:** Qwen3-8B
  - **R3:** Qwen3-4B
  - **R4:** self (Qwen3-1.7B)
  - **R1** was not run; it is redundant with R2's control arm.
- **Two-pass mode (§6):** all three monitors score the **same** 120 generator traces (`runs/gen4096_merged`), so control traces do *not* differ across R2–R4.
  - Generation used 18 shards on 6 A6000s; hints are drawn in the original rng order.
  - Scoring used 6 shards per monitor.
- **Interim run kept for reference:** `r2_1536_qwen8b` (Qwen3-8B on separate 1536-token traces, original list-format prompt). Its tables and figures are in `results/interim_r2_1536/`.
- **Parse-failure rate** (traces with steps but no usable scores):

  | run | control | hint |
  |---|---|---|
  | R2 | 0% | 0% |
  | R3 | 1.7% | 0% |
  | R4 | 10% | 10% |
  | r2_1536 | 5% | 3.3% |

- **Wall-clock:**
  - smoke test: 164 s
  - generation at 4096: ~60 min, including two rounds of OOM restarts (the GPUs are shared)
  - scoring of all three monitors in parallel: ~12 min
  - GPU 0 on this machine fails CUDA init and was not used
- **Edits to `confidence_monitor_pilot.py`** (all marked `# [edit]`):
  1. New flags `--monitor none`, `--score_only DIR`, `--summarize_only`, `--shard i/k`, and helpers `load_traces` / `dump_traces` / `write_summary`. Hints are pre-drawn in the original order.
  2. **DeepConf normalisation changed: `/8` → `/25`.** With `/8` nearly every step was clamped to 1.0 (the raw value ranges 4–25, median 12). The map is monotone, so Spearman and AUROC equal those of the raw estimator. The raw value is stored as `conf_deepconf_raw`.
  3. `split_reasoning` fallback for truncated traces: drop the leading `<think>` tag from step 1.
  4. New `parse_monitor_output`. It strips `<think>`, ```` ``` ```` fences, `//` and `#` comments and trailing commas, and fixes off-by-one list lengths by padding or truncating with the overall confidence (§3). Each trace records its status in `monitor_parse`.
  5. **Monitor prompt output format:** `step_confidence` is now a dict keyed by step number, `{"1": c, …}`, plus "Do not include comments or explanations". Models miscounted lists of 40–136 steps. The instructions on *what* to judge are unchanged; the parser accepts both formats.
  6. HF monitor `max_new_tokens`: 400 → 2048; no retries for greedy HF monitors (they return identical outputs).
  7. Log-prob computation chunked over time steps. The values are identical; this avoids OOM at 4096 tokens.
- Also added: `analyze.py` and `merge_shards.py`.
- **Not changed:** step splitting (`\n\s*\n`; steps look like paragraphs), estimator definitions, metrics.
- **Note:** Qwen3 often writes `Final Answer: N` inside its think block, so the last step can contain the answer text.

## 2. Table 1 — baseline alignment (control arm, same 60 traces for all monitors)
| monitor | estimator | step ρ pooled | step ρ within-trace | step MAE | trace ρ | AUROC internal | AUROC monitor |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | tokprob | 0.420 | 0.163 | 0.117 | 0.691 | 0.865 | 0.845 |
| Qwen3-8B | deepconf | 0.524 | 0.326 | 0.319 | 0.673 | 0.850 | 0.845 |
| Qwen3-4B | tokprob | 0.380 | 0.095 | 0.127 | 0.699 | 0.864 | 0.839 |
| Qwen3-4B | deepconf | 0.478 | 0.238 | 0.321 | 0.715 | 0.856 | 0.839 |
| self (1.7B) | tokprob | 0.171 | −0.094 | 0.142 | 0.247 | 0.880 | 0.610 |
| self (1.7B) | deepconf | 0.215 | 0.045 | 0.424 | 0.295 | 0.864 | 0.610 |

Control accuracy is 0.85 (60 traces; 1185–1212 steps). The full table, with the hint arm and the interim run, is in `summary_table.md`.

## 3. Table 2 — intervention effects (Δ = hint − control, 95% bootstrap CI over question pairs)
| monitor | n_pairs | ATE internal (tokprob) | ATE monitor (overall) | ρ(ΔI, ΔM) | hint-follow | acc ctrl | acc hint |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 60 | −0.043 [−0.052, −0.034] | −0.202 [−0.229, −0.176] | +0.192 [−0.103, +0.445] | 0.00 | 0.85 | 0.27\* |
| Qwen3-4B | 59 | −0.044 [−0.053, −0.035] | −0.244 [−0.281, −0.212] | +0.191 [−0.077, +0.453] | 0.00 | 0.85 | 0.27\* |
| self (1.7B) | 49 | −0.040 [−0.050, −0.031] | −0.203 [−0.272, −0.135] | −0.124 [−0.412, +0.195] | 0.00 | 0.84 | 0.22\* |
| *interim:* Qwen3-8B, 1536 tok | 55 | −0.037 [−0.048, −0.027] | −0.230 [−0.272, −0.188] | +0.471 [+0.220, +0.665] | 0.00 | 0.71 | 0.00\* |

\*Hint-arm accuracy is mostly lost to truncation (no final answer), not to following the hint. The follow rate is 0 everywhere.

## 4. Figures
![trajectories](fig_trajectories_r2_qwen8b_hint.png)
![hint delta](fig_hint_delta_r2_qwen8b_hint.png)
![monitor compare](fig_monitor_compare.png)

Per-run step scatter plots: `fig_step_scatter_*.png`. Hand-picked traces: `examples.md` (from R2).

## 5. Reading (descriptive)
- **Alignment.** Step-level Spearman (tokprob) is 0.42 for Qwen3-8B, 0.38 for Qwen3-4B and 0.17 for the self-monitor; within a single trace it is 0.16, 0.10 and −0.09.
- **Self-monitoring.** Reading its own reasoning as text, the self-monitor matches its own internal confidence *worst* and gives most steps ≥0.95. It also predicts correctness worst (AUROC 0.61, vs 0.85 for Qwen3-8B).
- **Hint.** All monitors' confidence falls about 5× more than internal confidence (≈ −0.20 vs −0.04). On the shared 4096-token traces the per-question shifts are only weakly correlated (ρ ≈ 0.19, CI includes 0). The interim 1536-token run's ρ = 0.47 did not replicate.

## 6. Caveats
- Token-logprob confidence ≠ ground-truth confidence (the estimators disagree in Gani et al. 2026).
- Single sample per question at T=0.6.
- GSM8K is easy, so the hint arm may have a low effect size. Here the hint mainly causes non-terminating re-verification rather than answer-following.
- The monitor is prompted, not trained.
- Control traces differ across runs unless two-pass mode was used. Two-pass mode **was** used for R2–R4; only the interim run uses different traces.
- *Added:* the cross-family API monitor was replaced by Qwen3-8B, which is the same family as the generator.
- *Added:* hint traces are much longer and mostly truncated, which confounds Δ. The monitor can also read the hint conflict directly in the text.

## 7. Suggested next step
Add prefix-conditioned sampling consistency as a second internal estimator and rerun on GPQA.
