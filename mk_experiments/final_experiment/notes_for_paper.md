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

### Monitors: two families, each with one model smaller and one larger than A
| family | smaller than A | larger than A |
|---|---|---|
| OpenAI gpt-oss | `openai/gpt-oss-20b` (21B total, 3.6B active, MoE) | `openai/gpt-oss-120b` (117B total, 5.1B active, MoE) |
| Mistral | `mistralai/Ministral-3-14B-Reasoning-2512` (14B, dense) | `mistralai/Mistral-Small-4-119B-2603` (119B total, 6.5B active, MoE) |

- Both families differ from A's (Qwen), so a monitor never shares A's training lineage.
- Two families, each with a smaller and a larger model, separate the effect of monitor size from the effect of
  monitor family.
- All four are reasoning models.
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
- A's decoding settings: not decided yet.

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
- Which file or config is used: not decided yet.

## Sources for the metrics

- Fu, Wang, Tian & Zhao. *Deep Think with Confidence* (DeepConf). arXiv:2508.15260. ICLR 2026 per the user; confirm
  the venue on OpenReview (id 8LqHs0KIM7) before citing.
- Gani, Meskin, Liu & Cohan. *Quantifying Faithful Confidence Expression in Large Reasoning Models*.
  arXiv:2606.03969 (2026).
- Boppana, Ma, Loeffler, Sarfati, Bigelow, Geiger, Lewis & Merullo. *Reasoning Theater: Disentangling Model Beliefs
  from Chain-of-Thought*. arXiv:2603.05488 (2026).
- Earlier pilot citations (Kadavath 2022, Azaria & Mitchell 2023, Marks & Tegmark 2024, Orgad 2024, Zhang 2025,
  Xiong 2024, Xiao 2025): see `../PLAN.md`.
