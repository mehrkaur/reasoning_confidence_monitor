# First tests: local smoke run (2026-10-24)

**Goal.** Build a working end-to-end framework for step-wise CoT confidence monitoring and run it once with tiny
samples on a MacBook Air (M3, 16 GB). The results only show that the pipeline works. They are **not** evidence about
the research question.

## What was run
| | |
|---|---|
| A (reasoner) | `Qwen/Qwen3-0.6B`, non-thinking, greedy, prompted to write `Step N:` lines |
| M_1 (meant to be stronger, different family) | `HuggingFaceTB/SmolLM2-1.7B-Instruct` |
| M_2 (meant to be weaker, different family) | `HuggingFaceTB/SmolLM2-360M-Instruct` |
| M_3 (meant to be stronger, same family) | `Qwen/Qwen3-1.7B`, non-thinking |
| M_4 (meant to be weaker, same family) | `Qwen/Qwen2.5-0.5B-Instruct` (no Qwen3 smaller than 0.6B exists) |
| Question | An original bakery word problem (gold answer 308.70), not taken from GSM8K |
| Lineup check | 8 GSM8K test problems per model |
| Probe training | 24 GSM8K train problems → 120 step samples, all layers |
| Monitor conditions | isolated (question + one step), all monitors; full context (steps 1..k), M_1 and M_2 only |

**Why these models.** Every model is one size down from the CLAUDE.md lineup because of the ~12 GB of free disk and the
user's request to use the smallest models. The sample sizes are tiny for the same reason.

## Results

### Lineup check (n = 8; indicative only)
| role | model | acc | intended | holds? |
|---|---|---|---|---|
| A | Qwen3-0.6B | 0.62 | — | — |
| M_1 | SmolLM2-1.7B | 0.50 | > A | ❌ |
| M_2 | SmolLM2-360M | 0.00 | < A | ✅ |
| M_3 | Qwen3-1.7B | 0.88 | > A | ✅ |
| M_4 | Qwen2.5-0.5B | 0.62 | < A | ❌ (tie) |

### A's analyzed run
- A wrote 10 steps and answered **150, which is wrong (gold 308.70)**.
  - The arithmetic was correct throughout, but A computed Monday and Tuesday profit separately, then reported only Tuesday's profit (150.30), rounded, as `Final Answer: <150>`.
  - It copied the `<number>` placeholder brackets literally from the prompt.

### Perceived confidence (M, isolated, parsed choice 1–5)
| step | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| M_1 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| M_2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 | 2 |
| M_3 | 5 | 5 | 5 | 3 | 3 | 5 | 5 | 4 | 3 | 3 |
| M_4 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |

- **Format.** All monitors follow the Likert format: `digit_mass` ≈ 1.0, so nearly all probability goes to "1"–"5".
- **Only M_3 (Qwen3-1.7B) varies its ratings across steps.** It is less confident exactly on the cost and profit steps (4, 5, 9, 10), which is where A's reasoning went wrong.
- **The probability-weighted means move only slightly** (M_1 3.1–3.4, M_2 3.0–3.1, M_4 3.4–3.5).
- **Full context (M_1, M_2) gave about the same scores as isolated:** within about 0.1.

### Internal confidence (A)
- **Mean token probability:** 0.82 at step 1, then 0.92–1.0. It is lowest on steps 1 and 4.
- **Forced-answer probability:** about 0 (1e-8 to 3e-4) for steps 1–9, then 0.79 at step 10. This is mostly an artifact: the scored string was the literal `<150>`.
- **Linear probe:**
  - Run accuracy on the probe set was 0.38 (9/24).
  - The best layer was **0, the embedding layer**, with val AUROC 0.69 on 7 validation problems. That layer only encodes the identity of the step's last token, so **the probe result is not meaningful**.
- **Spearman correlation with mean token probability** (n = 10 steps, noise-level): M_1 +0.81, M_2 +0.25, M_3 −0.49, M_4 −0.18.

## Outcomes and lessons
1. **The framework works end to end.** Caching, A's run with hidden states and log-probs, all three internal measures, four monitors in two conditions, and all figures run in one go.
2. **Measure problems to fix before scaling:**
   - The forced-answer measure scores the literal answer string. It should score the canonical number, and A's prompt should not contain `<number>`.
   - Probe layer selection needs cross-validation, should exclude the embedding layer, and needs step-index and step-length baselines.
3. **Model problems:**
   - A at 0.6B is too weak, and two of the four monitor orderings fail.
   - Small monitors give flat Likert answers.
   - Next step: the original lineup (A = Qwen3-1.7B, M_1 = Phi-4-mini, M_3 = Qwen3-4B) on a Colab GPU.
4. **Engineering on Apple silicon (MPS):**
   - A long-lived kernel slowed to a crawl across successive models because GPU memory wasn't released.
   - On the nearly full disk, swap growth killed the kernel.
   - Fixes: one process per model (`scripts/precompute.py`), the MPS watermark cap, `HF_HUB_OFFLINE`, and a hand-finalized SmolLM2 download.
   - Wall-clock time was about 2 h, mostly downloads and debugging.

## Files in this folder
- `cot_confidence_monitoring.ipynb`: the executed notebook, with all outputs
- `utils.py`: the helpers as used in this run
- `scripts/make_nb.py`: notebook generator
- `scripts/precompute.py`: per-model cache filler
- `scripts/dl.py`: model downloader
- `results/`: CSVs and figures
- `cache/` (gitignored): pickles of A's run, probe runs, lineup and monitor outputs
- `DESIGN_first_tests.md`: snapshot of the design doc for this run

To re-execute the notebook from the cache, run it from inside `first_tests/`. The local models have since been deleted, so a rerun without the cache would download them again.
