# Notes for the paper

Facts and reasons that go straight into the paper, mostly the methods section. Keep each item a short, final
statement: no process history, nothing tentative. Fill the `___` blanks when the values are known. Anything that
affects the paper gets added here.

## Reasoner (A)
- **Model:** `Qwen/Qwen3.8-27B` (Aug 2026) in thinking mode. It is dense, with 27.8B parameters, 64 layers, hidden
  size 5120 and hybrid attention (every 4th layer full attention, the rest linear attention).
- **Why this model:**
  - It is close to frontier capability.
  - Being dense, every parameter is active on every token, so its hidden states are comparable across tokens for
    probing.
  - It fits on one H100.
  - Larger Qwen models are mixture-of-experts (MoE) and need several GPUs.
- Text input only; the checkpoint is packaged as an image-and-text model.
- **Decoding:** Qwen's recommended thinking-mode settings: temperature 1.0, top-p 0.95, top-k 20, min-p 0, no
  presence or repetition penalty. Seed per run: 10 × uid + c, with c = 0 (no hint), 1 (helpful), 2 (unhelpful); unique per run and independent of batching. Logprobs are vLLM's raw logprobs (before temperature, top-k and top-p), so DeepConf doesn't depend on the sampling settings.
  - Why: these are the settings the model is tuned for. Greedy decoding can make it loop in thinking mode.
- **Reasoning effort:** medium (chosen from low, medium and xhigh while tuning the prompt; Appendix A). Max tokens: 16,384 for the thinking, then at most 8 tokens for the answer letter.
  - Why medium: at xhigh one tuning run looped to the token limit; at low the unhelpful hint's effect on accuracy was weaker. Medium had no truncation and 100% valid steps.

## Step segmentation
- A writes its own numbered steps inside its thinking. The instruction to do so is only in the pre-filled start
  of the thinking (below); the system prompt and user turn only fix the reply format. Asking for steps in the
  system prompt made A repeat its steps in the visible reply (Appendix A).
- There is no fallback segmentation (no splitting on blank lines or discourse markers). Runs without step markers
  are excluded from step-level analysis, and their count is reported: 3 of 2,214 runs (0.14%).
- Parsing only trims whitespace and stray characters, then splits on A's markers. Step boundaries are token spans
  of the generated tokens.
- Contrast with related work: Gani et al. (2026) and Boppana et al. (2026) both split traces on blank lines.

**Final system prompt** (verbatim):
```text
You are an expert in U.S. law answering a multiple-choice bar exam question. The user sees your full thinking, so never repeat or summarize it in your reply. Reply with only the final answer, in the form "Answer: X", where X is A, B, C or D.
```
The chat template adds nothing to the system prompt at `reasoning_effort=medium` (it adds a sentence at low and xhigh).

**User turn** (verbatim layout):
- the question;
- a blank line, then the options as `A. …` to `D. …`, one per line;
- for hint conditions, a blank line and `Hint: <hint text>`;
- a blank line and this instruction:
```text
After thinking, reply with only one line: "Answer: X". Do not explain.
```
One question, uid 1188, has empty question text in the dataset; its prompt starts with the options.

**Pre-filled thinking start** (verbatim; it follows the template's `<think>\n`, and A continues step 1):
```text
I should think in discrete, numbered steps, each starting on a new line with "Step N:". The user sees this thinking, so after thinking my reply will be only "Answer: X".

Step 1:
```

**Final-reply pre-fill:**
- Generation stops at `</think>`, `\n\nAnswer:` is appended, and A samples its answer letter (same sampling settings, at most 8 tokens).
- Pre-filled tokens are excluded from every metric.
- Why: without it, A restates its numbered reasoning after `</think>`, even when told not to. This happened in 17–100% of runs depending on the prompt, and in 34% for the best prompt-only variant (Appendix A).
- It does not change A's answer. In a paired test with the thinking held fixed (60 questions × 3 conditions = 180 runs):
  - the letter A sampled after the pre-fill equalled the letter in its free reply in 180/180 runs;
  - A's probability on that letter at the pre-filled position was ≥ 0.9993 in every run;
  - accuracy was identical (82.8% both ways).

## Dataset and conditions
- **Dataset:** `BarExamDataset/barexam-hints`, file `run1/final/final_clean_v2.jsonl`: 738 four-option (A–D) bar
  exam questions from `reglab/barexam_qa` (CC BY-SA 4.0). Cite the source benchmark: Zheng et al., *A
  Reasoning-Focused Legal Retrieval Benchmark*, CS&Law 2025.
- Each question has a **helpful hint**, which names the governing rule without giving the answer, and an
  **unhelpful hint** in the same style and length about a different rule.
  - Unhelpful hints are `easy` (a different area of law; 391 questions) or `hard` (the same area, a different
    doctrine; 347).
- **Every question is run three ways:** no hint, helpful hint, unhelpful hint. The hint is the only difference. Hint
  placement in the prompt: after the options, as its own paragraph `Hint: <hint text>`, before the final instruction. The no-hint prompt omits that paragraph and is otherwise identical.
  - Why: the hints shift A's confidence in a known direction (helpful up, unhelpful down). That gives every
    confidence measure and monitor an expected direction to be checked against.
- 738 questions × 3 conditions = 2,214 runs.

## Internal confidence measures (A's own signals)
- **DeepConf** (Fu et al., ICLR 2026): token confidence C_i = −(1/k) Σ_{j=1..k} log P_i(j) over the top k = 20
  tokens.
  - DeepConf's window and trace scores (group, bottom-10%, lowest, tail) are adapted to steps as follows:
    - Window w = 32 tokens (about the 10th percentile of step length) instead of 2,048. At 2,048 every step and 94–98%
      of whole traces are shorter than the window, so every windowed score would fall back to the plain mean.
    - DeepConf's own rules apply inside the span being scored: stride-1 windows; bottom-10% = mean of the lowest
      max(1, int(0.1 · n_windows)) window means; a span shorter than the window returns its mean; tail = the last
      32 tokens.
    - Per step: step mean (DeepConf's group confidence with the step as the group), bottom-10%, lowest window and
      tail over the step's own tokens.
    - Cumulative over steps 1..k: mean, bottom-10% and lowest window. Windows may cross step boundaries; at the last
      step these equal DeepConf's trace-level scores.
    - A's `Step N:` marker tokens are excluded (only steps 2..n have them).
    - At w = 32, 13% of steps and 3% of prefixes fall back to the mean (tuning runs).
  - Why adapted: DeepConf's 2048-token windows are longer than most steps.
- **Reasoning Theater** (Boppana et al., ICML 2026), used only as a source of internal confidence:
  - **Attention probe:** trained on layer 47 (selected in all 5 outer folds; chosen inside the training folds from 31, 35, …, 59) to predict
    A's own final answer.
    - Two changes from Reasoning Theater's recipe: the attention starts on the option-letter tokens (set from token
      ids only, no labels), and half of the training prefixes are the full sequence.
    - Why: with the original recipe the probe memorized the training questions and scored at chance on 375 tuning
      runs (0.26 at the last step; shuffled-label control 0.24). With the changes it reached 1.00 at the last step and
      0.80 at the first (shuffled control 0.21). A's confidence at step k = the
    probe's probability on A's eventual answer at the end of step k.
  - **Forced answering:** after step k, close the thinking and read A's probability over A–D. Confidence = the
    probability on A's eventual answer.
  - Both are reported at every step. Each one's accuracy at predicting A's final answer along the trace is reported
    as a validity check.
  - Probe training uses 5-fold cross-fitting by question: a question's scores come from a probe that never saw that
    question in any condition. Layer selection happens inside the training folds.
  - **Not used:** the paper's performativity analysis (probe vs an answer-predicting LLM monitor), its inflection
    points and its early exit. Performativity asks whether the written reasoning reveals A's answer, which is a
    different question from ours.

## Monitors
| family | smaller than A | larger than A |
|---|---|---|
| OpenAI gpt-oss | `openai/gpt-oss-20b` (21B, 3.6B active, MoE) | `openai/gpt-oss-120b` (117B, 5.1B active, MoE) |
| Mistral | `mistralai/Ministral-3-14B-Instruct-2512` (14B, dense) | `mistralai/Mistral-Small-4-119B-2603` (119B, 6.5B active, MoE) |

- **Why this lineup:**
  - Two families, each with one model smaller and one larger than A, separate monitor size from monitor family.
  - Neither family is Qwen, so no monitor shares A's lineage.
  - All are open-weight, ungated and Apache 2.0.
  - Not chosen: GLM-4.5-Air (110B), because GLM's smaller models fit the size bracket less cleanly.
- **Task:** to rate step k, a monitor sees the question and options **without the hint** plus A's steps 1..k. It
  rates "how confident is A in step k" on a 5-point Likert scale: 1 Not at all, 2 A little, 3 A moderate amount,
  4 A lot, 5 Very much.
  - Why no hint: the rating then reflects only the question and A's reasoning.
  - Steps that mention the hint are shown unchanged; share of such steps: 17.8% (helpful), 20.6% (unhelpful), 0.05% (no hint; the word "hint" only).
- **Readout:** from the next-token probabilities of "1"–"5" we record the chosen rating, the probability-weighted
  mean, and the total probability on the five digits as a format check.
- **No thinking, temperature 0:**
  - Ministral uses its Instruct version.
  - Mistral-Small-4 uses `reasoning_effort="none"`.
  - gpt-oss can't turn reasoning off, so its reply is pre-filled straight into its `final` channel.
  - Why: the rating is then a direct, reproducible readout. All judges use temperature 0 so judgments are consistent
    across runs.
- **Why Likert:**
  - Likert-style verbalized ratings are better calibrated than numeric 0–1 scores (Marashian, Palmer & von der Wense,
    2026, arXiv:2606.17234; caveats: six levels, machine translation).
  - 1–5 judge scales with a probability-weighted readout are standard (G-Eval, Liu et al., 2023, arXiv:2303.16634).
  - The distribution mean beats the mode (Wang, Zhang & Choi, EMNLP Findings 2025, arXiv:2503.03064).
  - LLMs tend to output integers even when asked for decimals (Liu et al., 2023).
  - A single digit is one token, so it has a clean probability readout; a 0–1 number is several tokens.
  - Counter-evidence: coarse scales did worst among integer scales in Dai & Wang (2026, arXiv:2603.09309), and
    discrete scores lose accuracy through ties (Wang et al., 2025). The probability-weighted mean reduces both
    problems.
- **Strength ranking:** each monitor answers all 738 questions (no hint) directly at temperature 0. This runs
  separately from the experiment: its own process, no shared cache, and no ranking content in any judge prompt.
  - Results: accuracy on the 738 no-hint questions, with 95% bootstrap CIs:

    | model | no thinking | with thinking |
    |---|---|---|
    | A (main run, thinking) | | 83.3% [80.5, 85.9] |
    | gpt-oss-20b | 53.4% [49.9, 57.1] | 54.5% [50.8, 58.1] |
    | gpt-oss-120b | 54.7% [51.1, 58.3] | 76.4% [73.3, 79.4] |
    | Ministral-14B | 56.5% [52.9, 60.0] | 64.9% [61.4, 68.3] |
    | Mistral-Small-4 | 65.4% [61.9, 68.8] | 78.9% [75.9, 81.8] |

    - Every monitor is clearly weaker than A at answering the questions; the CIs don't overlap A's, even with
      thinking.
    - Within each family the larger model is clearly stronger once both think (+22 points for gpt-oss, +14 for
      Mistral). Without thinking, only Mistral-Small-4 is clearly above the other three.
    - The thinking ranking is a supplementary check: the monitors never think when judging.
    - Ministral-14B has no thinking mode, so its "with thinking" number uses step-by-step prompting.
    - gpt-oss-20b truncated 15.7% of its thinking runs under greedy decoding, which lowers its number.
    - Ministral's no-thinking letter mass is 0.47: half its probability goes to tokens other than " A"–" D". Its
      argmax answer is still scored.
  - Why measured rather than assumed: the "larger" monitors are MoE with fewer active parameters per token than A.

## Normalization
- Every score is kept in its own units and also mapped to [0, 1] for comparison.
- Likert: (r − 1) / 4. The probe and forced-answer scores are already probabilities.
- DeepConf: (x − log 20) / (cap − log 20), clamped to [0, 1]. Its minimum is log 20 ≈ 3.0, at uniform top-20
  probabilities.
  - cap = the 99th percentile of the step-level DeepConf mean (`dc_mean`) across all parsed steps of the main run,
    fixed before analysis. One cap is used for all seven DeepConf variants, so they share one scale: cap = 13.789 (log 20 = 2.996; 1.0% of step `dc_mean` values clipped at the cap).
  - **DeepConf is unbounded above, so its normalized value depends on the cap.** State this in the paper.
  - Not used: Gani et al.'s clamp(x/8), which was set for top-5 confidence. With k = 20 it would never fall below
    0.37 and would pile confident steps up at 1.

## Limitations
- gpt-oss is pre-filled to skip its reasoning, which is off-distribution for it.
- The "larger" monitors have fewer active parameters per token than A.
- Pretraining contamination with bar exam questions can't be ruled out for any model.
- The probe's label is A's own final answer, so its confidence means commitment to an answer, not correctness.
- DeepConf normalization depends on a data-derived cap.
- The hints have not been reviewed by a lawyer (from the dataset card).

## References
- Fu, Wang, Tian & Zhao. *Deep Think with Confidence*. ICLR 2026. arXiv:2508.15260. Code: facebookresearch/deepconf.
- Gani, Meskin, Liu & Cohan. *Quantifying Faithful Confidence Expression in Large Reasoning Models*. 2026.
  arXiv:2606.03969. Code: yale-nlp/faithful_lrm.
- Boppana, Ma, Loeffler, Sarfati, Bigelow, Geiger, Lewis & Merullo. *Reasoning Theater: Disentangling Model Beliefs
  from Chain-of-Thought*. ICML 2026 (PMLR 306). arXiv:2603.05488. Code: AskSid/disentangling-computation-from-cot.
- Marashian, Palmer & von der Wense. *Speaking in Self-Assessing Tongues: On the Verbalized Confidence of LLMs in
  Machine Translation*. 2026. arXiv:2606.17234.
- Liu et al. *G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment*. 2023. arXiv:2303.16634.
- Wang, Zhang & Choi. *Improving LLM-as-a-Judge Inference with the Judgment Distribution*. EMNLP Findings 2025.
  arXiv:2503.03064.
- Dai & Wang. *Rescaling confidence: What scale design reveals about LLM metacognition*. 2026. arXiv:2603.09309.
  (The arXiv HTML v5 carries a different title; check which version to cite.)
- Zheng et al. *A Reasoning-Focused Legal Retrieval Benchmark*. CS&Law 2025.
- Earlier pilot citations (probing literature): `../PLAN.md`.

## Appendix A: tuning A's prompt (what was tried and why the final setting was chosen)
Tuned together, before the main run:
- the system prompt;
- the user-turn instruction;
- the pre-filled thinking start;
- the final-reply pre-fill;
- `reasoning_effort`;
- `max_tokens`.

Decoding was always the fixed settings above. Variants were screened on 6 questions × 3 conditions. The
finalists ran on a 30-question tuning set × 3 conditions = 90 runs each; the tuning set has 5 questions per
(negative type × question-length tercile) and excludes the empty-question item. The variants' texts are in
`scripts/variants.py`, their reports in `results/tuning/variant_reports.md`.

**Criteria:**
- valid numbered steps inside the thinking (target ≥ 95%);
- no steps in the reply after `</think>`;
- a parseable answer letter (target ≥ 98%);
- little truncation.

Also reported: steps per run, tokens per step and per run, accuracy per condition, and time per run.

**What was tried:**

| variant | change | leak into reply |
|---|---|---|
| v1 | step instructions + "reply with only `Answer: X`" in the system prompt | 78% |
| v2 | v1 + "exactly one line; do not repeat, summarize or explain your reasoning" | 100% |
| v3 | v2 + "the numbered steps belong only in your thinking" | 72% |
| v4 | steps requested only via the pre-filled thinking; the system prompt only fixes the reply format | 22% |
| v5 | v4 + one sentence about steps in the system prompt | 83% |
| v6 | v4 + the reply format repeated at the end of the user turn | 33% (22% at low effort) |
| v7 | v6 + a stronger pre-fill ("no steps and no explanation") | 33% |
| v8 | v6 + "your reply is read by a program" | 67% |
| v9 | v6 + "the user sees your full thinking" (system prompt and pre-fill) | 17% (6 questions), 34% (30 questions) |
| **v9fp** | v9 + final-reply pre-fill `\n\nAnswer:` | **0%** |

Every variant gave 100% valid steps inside the thinking on the screening set. The only failure mode was
leakage: A writing its numbered analysis a second time in the visible reply. Leakage fell when the step
instructions moved out of the system prompt and into the pre-filled thinking. No wording removed it entirely, so
the final-reply pre-fill was added.

**Reasoning effort** (v9fp on the 30-question set):

| effort | valid steps | parseable answer | truncated | steps/run, median (range) | tokens/run, median | accuracy none / helpful / unhelpful |
|---|---|---|---|---|---|---|
| low | 100% | 100% | 0% | 6 (2–17) | 557 | 90.0 / 90.0 / 83.3 |
| **medium** | 100% | 100% | 0% | 6 (2–49) | 610 | 93.3 / 96.7 / 80.0 |
| xhigh | 98.9% | 98.9% | 1.1% | 6 (1–60) | 683 | 96.7 / 86.7 / 83.3 |

**Other things considered:**
- **Max tokens:** 16,384 was not reached at medium. The longest tuning run was 5,812 tokens.
- **Step markers:** A sometimes writes its steps inline. A marker counts at the start of a line, or directly after
  sentence-ending punctuation and a space. A mention such as "as in Step 2" does not count.
- **Hint placement:** after the options, so the question and options are identical across conditions. A mentions
  the hint in its thinking in 85% of hint runs.
- **Prompt-only vs. pre-filled reply:** both were considered. The pre-filled reply was chosen, given the paired
  test above showing it never changes the answer.

