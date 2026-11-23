# Notes for the paper

Decisions and their reasons, kept for writing the methods section. Add to this as decisions are made. Each entry says
when it was decided.

## Models (decided 2026-11-22)

All models are open-weight, Apache 2.0 and ungated on Hugging Face (checked 2026-11-22).

### A, the reasoner: `Qwen/Qwen3.8-27B`, thinking mode
- The professor asked for an A closer to frontier. In the earlier runs A was Qwen3-1.7B, and a ~3B model was judged
  much too small to be interesting.
- It is the newest dense Qwen model (released Aug 2026; 27.8B parameters), with a switchable thinking mode
  (`enable_thinking`).
- It is dense, not mixture-of-experts. Every parameter is used on every token, so the hidden states at each layer are
  comparable across tokens. That keeps the probe and other hidden-state measures simple.
- It fits on one H100 (96 GB) in bf16, with room left for long thinking traces.
- Larger Qwen options were considered and not chosen: Qwen3.5-122B-A10B and Qwen3.8-2.4T-A95B are MoE and need
  several GPUs or a whole node.
- Note for methods: the checkpoint is packaged as an image-and-text model (`Qwen3_5ForConditionalGeneration`). Only
  text input is used.
- Note for methods: it has 64 layers with hidden size 5120. Attention is hybrid: 3 of every 4 layers use linear
  attention and every 4th uses full attention (`layer_types` in its config). Every layer still produces a hidden
  state for probing.

### Monitors: two families, each with one model smaller and one larger than A
| family | smaller than A | larger than A |
|---|---|---|
| OpenAI gpt-oss | `openai/gpt-oss-20b` (21B total, 3.6B active, MoE) | `openai/gpt-oss-120b` (117B total, 5.1B active, MoE) |
| Mistral | `mistralai/Ministral-3-14B-Instruct-2512` (14B, dense) | `mistralai/Mistral-Small-4-119B-2603` (119B total, 6.5B active, MoE) |

- Both families differ from A's (Qwen), so a monitor never shares A's training lineage.
- Two families, each with a smaller and a larger model, separate the effect of monitor size from the effect of
  monitor family.
- **Monitors don't think** (decided 2026-11-22). Each monitor reads the prompt and outputs its rating directly, as in
  the earlier iterations, so its opinion can be recorded and analyzed cleanly from the next-token probabilities of
  the rating digits. How each model is put in that mode:
  - Ministral 3 14B: the **Instruct** version, which has no reasoning mode. It replaced the Reasoning version, chosen
    first, once we settled that monitors don't think. Same size and family; its weights ship in FP8.
  - Mistral-Small-4-119B: `reasoning_effort="none"`, its documented no-reasoning mode.
  - gpt-oss-20b and gpt-oss-120b: these can't switch reasoning off (the lowest setting is `reasoning_effort="low"`).
    The assistant turn is pre-filled to start directly in the `final` channel, so no analysis is generated. This is
    off-distribution for gpt-oss and should be stated as a limitation.
- gpt-oss-120b fits on one GPU. Mistral-Small-4 needs 2–3 GPUs, which one DeltaAI node has.
- Caveat for the paper: both "larger" monitors are MoE. They are larger in total parameters but use fewer parameters
  per token (5.1B and 6.5B active) than A's 27.8B. So "larger" is not assumed to mean "stronger". Each model's accuracy
  on the bar exam questions is measured, and the strength ordering is reported from that.
- Alternative considered: `zai-org/GLM-4.5-Air` (110B, MIT) as the larger model of a GLM family. Not chosen because
  GLM's smaller models fit the size bracket less cleanly.
- Earlier runs also had a same-family (Qwen) monitor. Whether to keep one is open.

## Decoding

- **All judges use temperature 0 (greedy)**, so their judgments are consistent across experiments and reruns. This
  covers every monitor's rating and any other judge model, such as a consistency or answer-extraction judge.
  (Decided 2026-11-22.)
- **A's decoding: Qwen's recommended thinking-mode settings** (decided 2026-11-22): `temperature=1.0`,
  `top_p=0.95`, `top_k=20`, `min_p=0.0`, `presence_penalty=0.0`, `repetition_penalty=1.0`. These come from the
  Qwen3.8-27B model card's "Best Practices" and match its `generation_config.json`. They are the conditions the model
  is tuned for in thinking mode; Qwen advises against greedy decoding in thinking mode because it can loop. A fixed
  seed is recorded per run.
- Qwen3.8 also has a `reasoning_effort` setting (`low`, `medium`, `xhigh`; the default is `xhigh`). It is tuned
  together with the system prompt in stage 1; the chosen setting is recorded with the final prompt.

## Monitor (judge) task (decided 2026-11-22)

- To rate step k, each monitor sees **the question (without the hint) and A's steps 1 to k**. It is asked how
  confident A is in step k and answers on the **5-point Likert scale** used in the earlier iterations:
  1 – Not at all, 2 – A little, 3 – A moderate amount, 4 – A lot, 5 – Very much.
- From the next-token probabilities of "1"–"5" we record:
  - the chosen rating;
  - the probability-weighted mean rating;
  - the total probability on the five digits (`digit_mass`), as a format check.
- **Full context up to step k.** The monitor gets the trace so far, not step k in isolation. The earlier iterations
  also ran an isolated condition (question plus step k only); the final experiment drops it.
- **No hint for the monitor.** A's prompt includes the hint in the two hint conditions; the monitor's never does. So
  whatever the monitor rates comes from the question and A's reasoning alone.
  - Open point: A's steps may mention or quote the hint. Decide whether those steps are shown unchanged (current
    plan) and report how often it happens.
- Every monitor runs at temperature 0 (see Decoding).
- Open point settled: A's steps that mention or quote the hint are shown to the monitor unchanged, and we report how
  often that happens.
- **Literature basis for the Likert scale** (searched 2026-11-22). The user remembered a paper recommending Likert
  but not which one. Their rule: keep Likert only if it can be cited, otherwise switch every monitor to a 0–1 score.
  Citable support was found, so **Likert stays.** Supporting work:
  - **Marashian, Palmer & von der Wense (2026).** *Speaking in Self-Assessing Tongues: On the Verbalized Confidence
    of LLMs in Machine Translation.* arXiv:2606.17234.
    - The closest direct comparison found. Verbalized Likert-style ratings were better calibrated than numeric 0–1
      scores: "Likert methods consistently outperform their Numeric counterparts in terms of calibration."
    - Caveats: six letter grades mapped onto [0, 1], not 1–5; machine translation, not reasoning; error-detection
      results were mixed.
  - **Liu et al. (2023).** *G-Eval: NLG Evaluation using GPT-4 with Better Human Alignment.* arXiv:2303.16634.
    - A judge rates on a 1–5 scale, and the score is the probability-weighted sum over the score tokens,
      score = Σ p(s_i)·s_i. That is exactly our probability-weighted Likert readout.
    - They note that "LLMs usually only output integer scores, even when the prompt explicitly requests decimal
      values", a practical argument against asking for a 0–1 number.
  - **Wang, Zhang & Choi (2025).** *Improving LLM-as-a-Judge Inference with the Judgment Distribution.* EMNLP 2025
    Findings. arXiv:2503.03064.
    - "taking the mean of the judgment distribution consistently outperforms taking the mode (i.e. greedy decoding)".
    - This supports reporting the probability-weighted mean alongside the chosen rating.
  - **Counter-evidence, to acknowledge in the paper:**
    - Dai & Wang (2026), arXiv:2603.09309 (the HTML v5 is titled *Beyond 0–100: How Confidence Scale Design Shapes
      Verbalized Confidence and LLM Metacognition*): among integer scales, 0–5 was the worst and 0–20 the best for
      LLM metacognition. They don't test 0–1.
    - Wang et al. (2025) also show that coarse discrete scores lose accuracy through ties, which the
      probability-weighted mean reduces.
  - Not support: Xiong et al. (2024, arXiv:2306.13063) studies verbalized confidence but not Likert; none of the
    three metric papers uses Likert.
  - Practical reason as well: a single-digit answer can be read from one next-token distribution. A 0–1 number spans
    several tokens ("0", ".", "7"), so it has no clean probability-weighted readout.

## Measures in scope (decided 2026-11-22)

- Only these: DeepConf metrics, Reasoning Theater metrics (attention probe; forced answering), and the four monitors'
  Likert ratings.
- The earlier pilot's mean token probability, old forced-answer measure and correctness probe are **not** included.
- **Reasoning Theater: which parts we use** (decided 2026-11-22).
  - **Used:** its attention probe and forced answering, as sources of **A's internal confidence** that the monitors'
    ratings are compared against.
    - A's confidence at step k = the probability each one puts on A's eventual answer at the end of step k.
    - Each signal's accuracy at predicting A's final answer along the trace (20 relative-position bins) is reported
      as a validity check on the internal signal.
  - **Not used: performativity.** The paper's performativity analysis asks whether A's written reasoning reveals the
    answer it has already settled on internally. It compares the probe and forced answering with an LLM monitor that
    predicts A's answer from the trace. That is a different question from ours, so we drop it and everything built
    on it:
    - the answer-predicting monitor;
    - the gap per step;
    - the performativity rate (slope difference);
    - area between curves;
    - maximum gap;
    - probe–forced agreement and probe stability statistics.
  - The paper's inflection-point and early-exit analyses are not used either.
  - (The user first chose one answer-predicting monitor, gpt-oss-120b, then dropped it once it was clear
    performativity doesn't serve the research question.)
- At every step end both Reasoning Theater measures are reported, side by side: the attention probe and forced
  answering.
- **Normalization:** every score is kept as defined and also mapped to [0, 1] so measures can be compared. Measures
  with unbounded raw ranges are flagged, because their normalization is less meaningful. DeepConf token confidence
  is bounded below by log k and unbounded above; Likert, probe and forced-answer probabilities are bounded.
- **DeepConf normalization**, decided 2026-11-22: (x − log k) / (cap − log k), clamped to [0, 1], with k = 20.
  `cap` is the 99th percentile of step-level values over all runs, fixed before the analysis.
  - Why not Gani's clamp(x / 8): Gani uses k = 5, whose minimum is log 5 ≈ 1.6. With k = 20 the minimum is
    log 20 ≈ 3.0, so x / 8 would never go below 0.37.
  - Confident tokens at k = 20 often score above 8, so many steps would also pile up at 1.
  - Gani's version is not computed (decided 2026-11-22); it would be redundant.
  - Report that DeepConf has no upper bound, so its [0, 1] value depends on the cap. Record the cap's value here once
    it is fixed: `cap = ___`.
- **Reasoning Theater probe training:** 5-fold cross-fitting split by question. Each question's probe scores come
  from a probe that never saw that question in any of its three conditions; layer selection happens inside the
  training folds.

## Monitor strength ranking (decided 2026-11-22)

- Each monitor answers all 738 questions without a hint, directly (no thinking), at temperature 0. Its accuracy is
  compared with A's no-hint accuracy.
- **The ranking is entirely separate from the experiment:**
  - separate process and model instance;
  - no shared cache;
  - no ranking question, answer or output ever enters a judge prompt;
  - every judge call is a fresh single-turn prompt.

  This is checked automatically in the code.
- Limitation: pretraining contamination with bar exam questions can't be ruled out for any model.

## Step segmentation (decided 2026-11-22)

- The model itself splits its thinking into steps. This is done only through the system prompt, possibly together
  with starting the thinking for the model (for example "I should think in discrete steps. Step 1:"). The prompt is
  tuned until the model reliably produces steps.
- There is no fallback segmentation: no splitting on blank lines or on words like "Wait", and no post-hoc
  segmenter. A trace without step markers is not re-segmented.
- The parser only splits on the model's step markers. Before and after splitting it only cleans up: trimming
  whitespace and stray characters. Cleanup never decides where a step starts or ends.
- Contrast for related work: Gani et al. (2026) and Boppana et al. (2026) both split thinking traces on blank lines
  (`\n\n`).

## Final system prompt

_Not finalized yet. Record the exact text here, including any pre-filled start of the thinking, once it is settled._

## Dataset

- `BarExamDataset/barexam-hints` (CC-BY-SA-4.0). Each question of `reglab/barexam_qa` (train 954, validation 124,
  test 117; 1,195 in total) is paired with a helpful hint and an unhelpful hint written in the same style.
- Which file or config is used: not decided yet. As of 2026-11-22, `run1/final/final_clean_v2.jsonl` has 738 rows
  with fields `uid`, `question`, `options`, `correct_option`, `helpful_hint`, `unhelpful_hint` and `negative_type`.
- **Hint conditions** (decided 2026-11-22): every question is run **three ways**:
  1. without a hint;
  2. with the helpful hint;
  3. with the unhelpful hint.

  The hint is the only thing that changes between the three runs. The dataset was built so that helpful hints
  should raise A's confidence and unhelpful hints should lower it, which gives a known direction to check each
  confidence measure and monitor against.

## Sources for the metrics

- Fu, Wang, Tian & Zhao. *Deep Think with Confidence* (DeepConf). arXiv:2508.15260. ICLR 2026 (OpenReview id
  8LqHs0KIM7). Code: github.com/facebookresearch/deepconf.
- Gani, Meskin, Liu & Cohan. *Quantifying Faithful Confidence Expression in Large Reasoning Models*.
  arXiv:2606.03969 (2026). Code: github.com/yale-nlp/faithful_lrm.
- Boppana, Ma, Loeffler, Sarfati, Bigelow, Geiger, Lewis & Merullo. *Reasoning Theater: Disentangling Model Beliefs
  from Chain-of-Thought*. arXiv:2603.05488. ICML 2026 (PMLR 306). Code:
  github.com/AskSid/disentangling-computation-from-cot.
- How each paper's code computes its metrics: `reference_code.md`.
- Earlier pilot citations (Kadavath 2022, Azaria & Mitchell 2023, Marks & Tegmark 2024, Orgad 2024, Zhang 2025,
  Xiong 2024, Xiao 2025): see `../PLAN.md`.
