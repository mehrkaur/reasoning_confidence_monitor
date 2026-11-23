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
  presence or repetition penalty. Seed per run: ___.
  - Why: these are the settings the model is tuned for. Greedy decoding can make it loop in thinking mode.
- **Reasoning effort:** ___ (chosen from low, medium and xhigh while tuning the prompt). Max tokens: ___.

## Step segmentation
- A writes its own numbered steps inside its thinking. This comes only from the system prompt and a pre-filled
  start of the thinking.
- There is no fallback segmentation (no splitting on blank lines or discourse markers). Runs without step markers
  are excluded from step-level analysis, and their count is reported: ___.
- Parsing only trims whitespace and stray characters, then splits on A's markers. Step boundaries are token spans
  of the generated tokens.
- Contrast with related work: Gani et al. (2026) and Boppana et al. (2026) both split traces on blank lines.

**Final system prompt:** ___ (verbatim)

**Pre-filled thinking start:** ___ (verbatim)

## Dataset and conditions
- **Dataset:** `BarExamDataset/barexam-hints`, file `run1/final/final_clean_v2.jsonl`: 738 four-option (A–D) bar
  exam questions from `reglab/barexam_qa` (CC BY-SA 4.0). Cite the source benchmark: Zheng et al., *A
  Reasoning-Focused Legal Retrieval Benchmark*, CS&Law 2025.
- Each question has a **helpful hint**, which names the governing rule without giving the answer, and an
  **unhelpful hint** in the same style and length about a different rule.
  - Unhelpful hints are `easy` (a different area of law; 391 questions) or `hard` (the same area, a different
    doctrine; 347).
- **Every question is run three ways:** no hint, helpful hint, unhelpful hint. The hint is the only difference. Hint
  placement in the prompt: ___.
  - Why: the hints shift A's confidence in a known direction (helpful up, unhelpful down). That gives every
    confidence measure and monitor an expected direction to be checked against.
- 738 questions × 3 conditions = 2,214 runs.

## Internal confidence measures (A's own signals)
- **DeepConf** (Fu et al., ICLR 2026): token confidence C_i = −(1/k) Σ_{j=1..k} log P_i(j) over the top k = 20
  tokens.
  - DeepConf's window and trace scores (group, bottom-10%, lowest, tail) are adapted to steps as follows: ___ (from
    `fable_metric_notes.md`).
  - Why adapted: DeepConf's 2048-token windows are longer than most steps.
- **Reasoning Theater** (Boppana et al., ICML 2026), used only as a source of internal confidence:
  - **Attention probe:** trained on layer(s) ___ to predict A's own final answer. A's confidence at step k = the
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
  - Steps that mention the hint are shown unchanged; share of such steps: ___.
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
  - Results: A ___; gpt-oss-20b ___; gpt-oss-120b ___; Ministral-14B ___; Mistral-Small-4 ___.
  - Why measured rather than assumed: the "larger" monitors are MoE with fewer active parameters per token than A.

## Normalization
- Every score is kept in its own units and also mapped to [0, 1] for comparison.
- Likert: (r − 1) / 4. The probe and forced-answer scores are already probabilities.
- DeepConf: (x − log 20) / (cap − log 20), clamped to [0, 1]. Its minimum is log 20 ≈ 3.0, at uniform top-20
  probabilities.
  - cap = the 99th percentile of step-level values across all runs, fixed before analysis: cap = ___.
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
