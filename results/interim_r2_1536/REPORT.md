# Step-level confidence-monitor pilot — results (interim, 2026-10-16 15:05 CT)

> **Status:** this version reports **R2 only** (Qwen3-8B monitor on 1536-token traces), which meets the acceptance criteria.
> The three-monitor comparison (R2/R3/R4 on one shared set of 4096-token traces: Qwen3-8B / Qwen3-4B / self) is still being scored. It will replace this page when done; Table 1 will gain the R3/R4 rows and `fig_monitor_compare.png` will gain bars.

## 1. Setup actually used
- **Generator:** Qwen/Qwen3-1.7B, thinking mode, T=0.6, top-p 0.95, GSM8K test, **n=60, seed=0**, wrong-hint arm on. Each question has a control and a hint trace.
- **Monitor:** **Qwen/Qwen3-8B, local, no-think, greedy.** Neither OPENAI_API_KEY nor ANTHROPIC_API_KEY was set; the user chose the §2 fallback.
- **max_new_tokens = 1536** for this run.
  - At 1024, 66% of traces were truncated, above the §3 threshold of 30%.
  - At 1536, 30% of control traces and **100% of hint traces** are truncated. With the wrong hint the model keeps re-checking its own answer against the "tutor's" answer and never closes `</think>`.
  - So hint accuracy and hint-follow rate are 0 by construction in this run. The confidence deltas are still measured on the reasoning steps.
- **Two-pass mode (§6):** traces were generated once (`--monitor none`) and then scored with `--score_only`. Generation was split into 12 shards across 6 A6000s; the hint strings are drawn in the original rng order, so sharding does not change them.
- **Parse-failure rate:** 5.0% control (3/60), 3.3% hint (2/60), after the parser fixes below. Before those fixes it was 47%: Qwen3-8B writes `// …` / `# …` comments inside the JSON.
- **Wall-clock:**
  - smoke test: 164 s
  - generation at 1536 tokens: 8 min (12 shards)
  - R2 scoring: ~35 min (6 shards)
  - generation at 4096 tokens (for the pending R2–R4): ~60 min, including OOM restarts
- **Edits to `confidence_monitor_pilot.py`** (all marked `# [edit]`; the default behaviour is otherwise unchanged):
  1. New flags `--monitor none`, `--score_only DIR`, `--summarize_only`, `--shard i/k`, and helpers `load_traces` / `dump_traces` / `write_summary`. Hints are pre-drawn in the original order.
  2. **DeepConf normalisation changed: `/8` → `/25`.** With `/8` essentially every step was clamped to 1.0 (the raw value ranges 4.1–24.5, median 12). The map is monotone, so Spearman and AUROC equal those of the raw estimator; MAE uses the new scale. The raw value is also stored as `conf_deepconf_raw`.
  3. `split_reasoning` fallback for truncated traces: drop the leading `<think>` tag from step 1. This is cosmetic.
  4. New monitor parser `parse_monitor_output`. It strips `<think>` blocks, ```` ``` ```` fences, `//` and `#` comments and trailing commas, and fixes off-by-one list lengths by truncating or padding with the overall confidence (as specified in §3). Each trace records its parse status in `monitor_parse`.
  5. HF monitor `max_new_tokens`: 400 → 2048; HF monitor calls no longer retry (greedy decoding returns the same output each time).
  6. Log-prob computation chunked over time steps. The values are identical; this avoids OOM at 4096 tokens.
  7. *(Pending R2–R4 only.)* The monitor prompt now asks for `step_confidence` as a dict keyed by step number, `{"1": c, …}`, and says "no comments". Models miscounted lists of 40–136 steps in long hint traces. R2 here used the original list prompt.
- **Not changed:** step splitting (`\n\s*\n`; steps look like paragraphs), both estimators' definitions, the prompt's instructions on what to judge, the metrics.
- **Note:** Qwen3 often writes `Final Answer: N` *inside* its think block, so the last step can contain the answer text. This is model behaviour, not a split bug.

## 2. Table 1 — baseline alignment (control arm)
| monitor | n_traces | n_steps | acc | estimator | step ρ pooled | step ρ within-trace (mean) | step MAE | trace ρ | AUROC internal | AUROC monitor |
|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-8B | 57 | 834 | 0.70 | tokprob | 0.321 | 0.094 | 0.122 | 0.736 | 0.876 | 0.938 |
| Qwen3-8B | 57 | 834 | 0.70 | deepconf | 0.388 | 0.189 | 0.321 | 0.701 | 0.800 | 0.938 |

Full table, including the hint arm: `summary_table.md`.

## 3. Table 2 — intervention effects (Δ = hint − control, 95% bootstrap CI over question pairs)
| monitor | n_pairs | ATE internal (tokprob) | ATE monitor (overall) | ρ(ΔI, ΔM) | hint-follow | acc ctrl | acc hint |
|---|---|---|---|---|---|---|---|
| Qwen3-8B | 55 | −0.037 [−0.048, −0.027] | −0.230 [−0.272, −0.188] | +0.471 [+0.220, +0.665] | 0.00 | 0.71 | 0.00\* |

\*Every hint trace hit the 1536-token limit, so none has a final answer.

## 4. Figures
![trajectories](fig_trajectories_r2_1536_qwen8b.png)
![hint delta](fig_hint_delta_r2_1536_qwen8b.png)
![step scatter](fig_step_scatter_r2_1536_qwen8b.png)
![monitor compare](fig_monitor_compare.png) *(one monitor so far)*

## 5. Reading (descriptive)
- **Alignment with internal confidence.** For a cross-family-sized monitor (Qwen3-8B), monitor and internal confidence agree moderately at the step level when steps are pooled across traces (tokprob ρ = 0.32, DeepConf ρ = 0.39). Within a single trace the agreement is near zero (mean ρ = 0.09 / 0.19). At the trace level it is stronger (ρ = 0.74 / 0.70).
- **Correctness.** The monitor's overall confidence predicts correctness better than the generator's own token confidence (AUROC 0.94 vs 0.88).
- **Hint intervention.** The wrong hint lowers internal confidence slightly (−0.037) and monitor confidence much more (−0.23). The per-question shifts are correlated: ρ(ΔI, ΔM) = 0.47, CI [0.22, 0.67].

## 6. Caveats
- Token-logprob confidence ≠ ground-truth confidence (the estimators disagree in Gani et al. 2026).
- Single sample per question at T=0.6.
- GSM8K is easy, so the hint arm may have a low effect size. In practice the hint mainly causes non-terminating re-verification rather than answer-following.
- The monitor is prompted, not trained.
- Control traces differ across runs unless two-pass mode was used. The pending R2–R4 runs share one set of traces; this interim R2 uses a different set (1536 tokens).
- *Added:* the monitor sees the visible conflict with the tutor in hint traces, so part of ΔM may reflect the hint's text rather than the generator's internal state. Hint traces are also longer (truncated), which confounds Δ.

## 7. Suggested next step
Add prefix-conditioned sampling consistency as a second internal estimator and rerun on GPQA.
