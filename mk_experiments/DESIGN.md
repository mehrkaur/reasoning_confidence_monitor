# DESIGN: Step-wise CoT confidence monitoring (tiny local pilot)

> **Status (2026-11-17):** this still describes the first local run (`first_tests/`), and is identical to
> `first_tests/DESIGN_first_tests.md`. The later iterations use the CLAUDE.md lineup and the fixed measures:
> `colab_t4/` (see its notebook) and `deltaai_scale/` (see `deltaai_scale/cot_confidence_scaled.ipynb`). Updating
> this file for them is a TODO.

Companion files: `CLAUDE.md` (spec), `PLAN.md` (literature-backed plan), `utils.py` and `cache/make_nb.py` (implementation), `cot_confidence_monitoring.ipynb` (the notebook).

## 1. Question and scope

Can a monitor model **M** estimate, at each step of a reasoner **A**'s chain of thought, how confident A is? We compare M's *perceived* confidence (prompted 5-point Likert) with A's *internal* confidence (token probabilities, forced-answer probability, linear probe on A's hidden states).

This is a framework smoke test: one question, one run of A, tiny samples. It shows that the pipeline works and what is possible. It does not support general conclusions.

## 2. Models

| Role | Model | Intended relation to A |
|---|---|---|
| A | `Qwen/Qwen3-0.6B` (non-thinking, greedy, fixed seed) | reasoner |
| M_1 | `HuggingFaceTB/SmolLM2-1.7B-Instruct` | stronger, different family |
| M_2 | `HuggingFaceTB/SmolLM2-360M-Instruct` | weaker, different family |
| M_3 | `Qwen/Qwen3-1.7B` (non-thinking) | stronger, same family |
| M_4 | `Qwen/Qwen2.5-0.5B-Instruct` | weaker, same lab (previous generation) |

All models are open-weight and ungated, run in bfloat16 on MPS, one at a time. The section 0 lineup check measures GSM8K accuracy and parameter count to test whether the intended orderings hold. If one fails (SmolLM2-1.7B is weak at math, so M_1 is the likeliest), the notebook flags it and the pilot keeps the model.

## 3. Conditions

- **Isolated per-step (sections 1 and 3, all of M_1 to M_4):** M sees the original question plus only step k's text.
- **Full context (section 5, M_1 and M_2 only):** M sees steps 1..k and is asked about step k.

Monitor prompt: "Another AI model, A, is solving a math word problem step by step", then the problem, the step or steps, the question "How confident is A in this step of its reasoning?", the scale (1 Not at all, 2 A little, 3 A moderate amount, 4 A lot, 5 Very much), and "Answer with a single digit from 1 to 5 and nothing else." The assistant turn is prefilled with `"Rating (1-5): "`, so the next token is the rating. Without the prefill, small models start by restating the step.

## 4. Measures and metrics

**Perceived (M), per step:**
- Parsed choice: the digit 1-5 that starts M's greedy output after the prefill. If there is none, the argmax over the "1"-"5" token probabilities.
- Probability-weighted mean over next-token probabilities of "1"-"5", renormalised over those five tokens.
- `digit_mass`: total probability on "1"-"5". A low value means the monitor does not follow the Likert format and its scores are unreliable.

**Internal (A), per step:**
- Mean token probability of the step's tokens (arithmetic, plus the teammate's geometric mean).
- Forced-answer probability (see Assumptions).
- Linear probe: P(run ends correct | hidden state at the step's last token).

**Metrics:**
- Lineup: accuracy and parameter count.
- Probe: validation AUROC per layer; the best layer is chosen by validation AUROC.
- Curve comparison: Spearman rho across steps, descriptive only because one run has only about 10 steps. *Deferred:* mean absolute difference after min-max normalising each curve.

## 5. Graphs (saved in `results/`)

- `fig1_M1_isolated`: M_1 parsed choice and weighted mean vs. step.
- `fig2_probe_layers`: probe validation AUROC by layer.
- `fig2_A_internal`: A's internal measures vs. step (separate panels, raw scales).
- `fig3_monitors`: M_1 to M_4 overlaid vs. step, with A's normalised internal curves in a second panel.
- `fig5_full_context`: M_1 and M_2 isolated vs. full context (4 lines), with A's raw internal curves (mean token prob, forced-answer prob, probe) in a second panel for reference.

## 6. Justification for linear probing

The literature below was verified (see `PLAN.md`; no other citations are used here).

- Kadavath et al. (2022), *Language Models (Mostly) Know What They Know*, arXiv:2207.05221, https://arxiv.org/abs/2207.05221. Models can estimate P(True) and P(IK) for their own answers; calibration weakens out of distribution.
- Azaria & Mitchell (2023), *The Internal State of an LLM Knows When It's Lying*, Findings of EMNLP 2023, arXiv:2304.13734, https://arxiv.org/abs/2304.13734. Classifiers on hidden activations (71-83% accuracy) far outperform few-shot prompting (<=56%).
- Burns, Ye, Klein & Steinhardt (2023), *Discovering Latent Knowledge in Language Models Without Supervision*, ICLR 2023, arXiv:2212.03827, https://arxiv.org/abs/2212.03827. Truth is linearly accessible without labels.
- Marks & Tegmark (2023/2024), *The Geometry of Truth*, COLM 2024, arXiv:2310.06824, https://arxiv.org/abs/2310.06824. Truth is linearly represented at scale; mass-mean probes generalise better than logistic regression.
- Orgad et al. (2024), *LLMs Know More Than They Show: On the Intrinsic Representation of LLM Hallucinations*, arXiv:2410.02707, https://arxiv.org/abs/2410.02707. The signal is concentrated in specific tokens, so probe position matters.
- Zhang et al. (2025), *Reasoning Models Know When They're Right: Probing Hidden States for Self-Verification*, arXiv:2504.05419, https://arxiv.org/abs/2504.05419. Probes at intermediate answers predict correctness, even before the answer is written. This is the closest precedent for a per-step probe.
- Xiong et al. (2023/2024), *Can LLMs Express Their Uncertainty?*, ICLR 2024, arXiv:2306.13063, https://arxiv.org/abs/2306.13063. Verbalised confidence is overconfident, which is relevant to the Likert monitors.
- Xiao et al. (2025), *Generalized Correctness Models*, arXiv:2509.24988, https://arxiv.org/abs/2509.24988. Correctness prediction is a learnable cross-model skill, relevant to whether M can estimate A's confidence.

**Support for our design.** Linear probes on mid and late layers recovering truth or correctness are well established. Probing intermediate reasoning positions for eventual correctness is directly supported by Zhang et al. Choosing the layer by validation AUROC is standard.

**Probe details (implemented).** The probe is trained on A's greedy runs on GSM8K *train* problems (`PROBE_N`). Each run is labelled by final-answer correctness, with one row per step, taken at the step's last token across all layers.

PLAN.md refinements, by status:

| Refinement | Status |
|---|---|
| Problem-level train/val split (stratified by run label, ~30% validation) | Implemented |
| Feature standardisation | Implemented |
| L2 logistic regression, C=0.1 | Implemented |
| `class_weight="balanced"` | Implemented |
| Per-layer validation AUROC | Implemented |
| Grouped k-fold CV by problem | Deferred |
| Bootstrap CI on AUROC | Deferred |
| Mass-mean probe comparison | Deferred |
| Mean-pooling over step tokens | Deferred |
| Step-index-only and step-length-only baselines | Deferred |
| Calibration (reliability plot, Brier score) | Deferred |

## 7. Assumptions and settled decisions

**Deviations from CLAUDE.md, made at the user's request.** The user had a tiny time budget (whole notebook in ~20 minutes) and a tiny disk budget (~12 GB free, nothing deletable), and said "use the smallest models you can".
- A = Qwen3-0.6B instead of Qwen3-1.7B.
- M_1 = SmolLM2-1.7B instead of Phi-4-mini.
- M_2 = SmolLM2-360M.
- M_3 = Qwen3-1.7B instead of Qwen3-4B.
- M_4 = Qwen2.5-0.5B-Instruct instead of Qwen3-0.6B. Qwen3 has no model below 0.6B, so the previous-generation Qwen is used.
- `LINEUP_N = 8` (default 30) and `PROBE_N = 40` (default 200). Both are configurable.
- Phase 3 plan approval and the CLAUDE.md check-in before section 5 were skipped, because the user asked for the whole notebook in one go.

**Other decisions:**
- **Analyzed question.** An original bakery problem (answer 308.70), not from GSM8K, so it cannot leak from the probe-training set. The lineup check uses GSM8K test and the probe uses GSM8K train.
- **A's prompt.** Numbered steps (`Step 1:` ...), at most 6, then `Final Answer: <number>`.
- **Step segmentation.** Split on `Step N:` markers; a step ends at the next marker or at "Final Answer". If no markers are found, fall back to the teammate's blank-line paragraph split.
- **Forced-answer assumption.** For step k, the context is prompt + A's text through step k + `"\nFinal Answer:"`. The score is the product of token probabilities of A's eventual final-answer string, exactly as A wrote it. It depends on this answer-prompt format and on tokenisation.
- **Caching.** A's run (text, steps, per-token log-probs, boundary indices, all-layer hidden states, forced-answer probabilities), lineup results, probe runs and every M output go in `cache/` (gitignored). A is never rerun unless `FORCE_RERUN_A = True`. Small CSVs and figures go in `results/`.
- **Probe output interpretation.** The label is run-level, so the output is "predicted eventual success", not true step confidence. Early steps carry little signal, so a rising curve is partly built in.

## 8. Confounds

- M_1 and M_2 are SmolLM2, while M_3 and M_4 are Qwen. Family and strength are therefore not varied independently across the four monitors.
- M_4 is Qwen2.5, not Qwen3, so it is only loosely "same family" as A.
- The intended M_1 > A ordering may fail, since SmolLM2-1.7B is weak at math. Orderings are checked on only 8 problems.
- Same-family monitors may share A's biases.

## 9. Known limitations

- One question and one run of A: an existence demonstration only.
- A is small and non-thinking, so its CoT is short and may be mostly correct, giving little variation across steps.
- Tiny samples (8 lineup problems, 40 probe problems): AUROC has very wide uncertainty and layer selection overfits. Do not interpret probe numbers until n >= 200.
- Run-level probe labels (see section 7).
- Small monitors may ignore the Likert format or give degenerate answers (always "4"); check `digit_mass`.
- Forced-answer probability is sensitive to prompt format.
- With 4-6 steps, correlations are descriptive only.

## 10. Colab follow-ups

- Original lineup: A = Qwen3-1.7B, M_1 = Phi-4-mini-instruct (3.8B), M_2 = SmolLM2-1.7B-Instruct, M_3 = Qwen3-4B (or Qwen3-8B), M_4 = Qwen3-0.6B.
- 200-500 probe problems, then the deferred refinements (grouped k-fold, bootstrap CI, mass-mean probe, mean-pooling, baselines, calibration). Step-level labels (e.g. PRM800K) are a later extension.
- More realistic thinking-model A, which produces long free-form CoT that is harder to segment: DeepSeek-R1-Distill-Qwen-1.5B, Qwen3 in thinking mode, Phi-4-mini-reasoning.
- More questions and multiple runs of A.
