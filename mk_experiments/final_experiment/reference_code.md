# Reference code: DeepConf, Gani et al., Reasoning Theater

How the three papers implement their metrics in code, read on 2026-11-22. Our code is written from scratch, step by
step; this file is so we know exactly what each metric computes and copy the definitions, not the code. Where the code
and the paper differ, the difference is noted, and **we follow the code**, because that is what produced the
published numbers.

**What our experiment uses** (everything else here is reference only):
- **Used:**
  - DeepConf token confidence (top-20) and its window and trace scores, adapted to steps (section 1);
  - Reasoning Theater's attention probe and forced answering (section 3).
- **Not used:**
  - DeepConf's voting, filtering and early stopping;
  - Gani et al.'s RCC, sampling consistency and faithfulness metrics. Gani's step-level DeepConf is background
    for adapting DeepConf to steps;
  - Reasoning Theater's CoT monitor, performativity statistics and inflection points.

To read the code again: `git clone --depth 1 https://github.com/<repo>` and check out the commit below.

| paper | repo | commit read |
|---|---|---|
| Fu, Wang, Tian & Zhao. *Deep Think with Confidence*. arXiv:2508.15260 | `facebookresearch/deepconf` (MIT) | `675529d` (2025-09-18) |
| Gani, Meskin, Liu & Cohan. *Quantifying Faithful Confidence Expression in Large Reasoning Models*. arXiv:2606.03969 | `yale-nlp/faithful_lrm` | `bc5fe95` (2026-06-21) |
| Boppana, Ma, et al. *Reasoning Theater: Disentangling Model Beliefs from Chain-of-Thought*. arXiv:2603.05488, ICML 2026 (PMLR 306, per the PDF) | `AskSid/disentangling-computation-from-cot` | `2b75a72` (2026-03-18) |

DeepConf's venue: ICLR 2026 per the user (OpenReview id 8LqHs0KIM7); the arXiv PDF doesn't state it.

---

## 1. DeepConf (`deepconf/utils.py`, `deepconf/processors.py`, `deepconf/wrapper.py`)

### Token confidence
- **Offline (what the paper's tables use):** `compute_confidence(logprobs)` takes vLLM's per-token logprob dict and
  returns `-mean(lp.logprob for lp in dict.values())`, rounded to 3 decimals.
  - The examples request `logprobs=20`. vLLM's dict holds the top 20 **plus the sampled token if it isn't among
    them**, so the mean is over 20 or 21 values. The paper's formula says exactly the top k.
  - vLLM returns logprobs from the model's raw distribution by default, before temperature and top-k/top-p. So the
    confidence doesn't depend on the sampling settings. (This is vLLM behaviour, not DeepConf's code; check it
    against the vLLM version we use and record the setting.)
- **Online (early stopping):** `ConfPerReqLogitsProcessor.compute_conf` applies softmax to the logits, takes exactly
  the top `conf_topk` probabilities, and returns `-sum(log p) / k`.
- **Higher value = more confident.** Peaked distribution → the top-k tail tokens have very negative logprobs → large
  value.

### Trace-level scores (all over tokens, never steps)
- `calculate_mean_confidence`: mean of all token confidences.
- `calculate_tail_confidence(tail_tokens=2048)`: mean over the last 2048 tokens (all tokens if shorter).
- `calculate_bottom_window_confidence(window_size=2048, bottom_percent=0.1)`:
  - window means over every sliding window of 2048 tokens, stride 1;
  - returns the mean of the lowest `int(n_windows × 0.1)` window means, or the minimum if that count is 1;
  - `bottom_percent=-1` returns the minimum window ("lowest group confidence");
  - **if the trace is shorter than the window, it returns the plain mean of all tokens.** Many of our steps and some
    traces will be shorter than 2048 tokens, so the window size has to be chosen for our trace lengths.
- `compute_least_grouped(confs, group_size)`: the list of sliding-window means (stride 1), used online.

### Voting, filtering, online stopping
- `weighted_majority_vote`: sum of confidence per answer; argmax.
- `filter_top_confidence(top_percent=0.1)`: keep traces at or above the 90th percentile of the chosen confidence.
- **Online:**
  - run 16 warm-up traces and take each one's minimum window confidence;
  - set the threshold `conf_bar = percentile(warmup_min_confs, 100 - confidence_percentile)`;
  - while a trace generates, once the window is full and its mean falls below `conf_bar`, the processor forces EOS;
  - the final vote keeps traces whose `min_conf ≥ conf_bar`, weighted by `min_conf`.
- These need many traces per question. They are for answer selection, not per-step confidence. We use DeepConf's
  confidence *measures*, not its voting or early stopping.

### Sampling settings in the paper (Table 11, read from the PDF)
| model | temperature | top-p | top-k | max length |
|---|---|---|---|---|
| Qwen3-8B / 32B | 0.6 | 0.95 | 20 | 32k |
| gpt-oss-20b / 120b | 1.0 | 1.0 | 40 | 130k (reasoning effort high) |

The prompt suffix for all models was "Please reason step by step, and put your final answer within \boxed{}."

### What we must record
- For every generated token of A: the top-20 logprobs (token id and logprob) **and** the sampled token's own
  logprob.
- The step each token belongs to, from **our own generated token ids** (see the pitfall in section 2).

---

## 2. Gani et al. (`experiment/deepconf.py`, `rcc.py`, `sampling.py`, `metrics.py`, `experiment_gpu.py`)

Setup in `experiment_gpu.py`:
- A generates with vLLM at temperature 0.6, `logprobs=5`, a max of 20,480 tokens and a fixed seed.
- Constants: `DEEPCONF_TOPK = 5`, `RCC_MU, RCC_DELTA = 0.5, 0.4`, `SAMPLE_MAX_TOKENS = 200`, `MAX_SAMPLE_STEPS = 20`.
- They also use a pooled LegalBench yes/no set, which is relevant to our bar exam questions.

### Steps
- `get_steps_from_think_block` takes the text between `<think>` and `</think>` and splits it on `\n\n+`. It returns
  `(start_char, end_char, stripped_text)` spans.
- **We don't do this.** Our steps come from A's own step markers.

### Step-level DeepConf
- `extract_deepconf_from_vllm_logprobs(topk=5)` sorts the returned logprobs, keeps the top 5 and takes the negative
  mean. Sorting drops the extra sampled token, so this is exactly top-5.
- Token confidences are mapped to a step's character range with `deepconf_for_char_range_with_offsets`, and the step
  value is their mean.
- `normalize_deepconf(v) = clamp(v / 8, 0, 1)`.
- They also compute trace-level mean, tail and bottom-window scores with DeepConf's defaults.
- **Pitfall:** they re-tokenize the generated *text* to get offsets. Re-tokenized ids can differ from the ids the
  model actually generated, which shifts the token-to-step mapping. We should keep the generated token ids and build
  offsets from them.

### RCC (Recurrent Confidence Chain), `rcc_scores_for_spans_from_hidden` (not used)
- Inputs:
  - H: the final-layer hidden states of prompt + generation, from one HuggingFace forward pass;
  - per-token probability of each **sampled** token;
  - the step spans.
- For each step i, in order:
  - E_prev = hidden states of the previous step's tokens; for the first step, the prompt's tokens.
  - E_i = hidden states of step i's tokens.
  - A = E_prev · E_iᵀ / √d, then softmax **over step i's tokens** (one row per previous token).
  - W = 1[softmax(A) ≥ μ] with **μ = 0.5**. The paper doesn't give μ; the code does.
  - r = W · c_i, where c_i is the sampled-token probabilities in step i.
  - q_i = mean of the nonzero entries of r. If all are zero, q_i = mean of r, which is 0.
  - p_1 = q_1; p_i = δ·q_i + (1 − δ)·p_{i−1}, with δ = 0.4. p_i is the RCC confidence of step i.
- Note: with a softmax over many step tokens, entries ≥ 0.5 are rare. A previous token passes only when it attends
  to a single token of step i, so q is often 0 for long steps. Check how often this happens on our data before
  trusting RCC.
- **To record:** the probability of each sampled token, and the final-layer hidden states for all tokens of prompt +
  trace. Store them, or recompute them in a forward pass.

### Sampling consistency (`sampling.py`, plus the judge in `experiment_gpu.py`) (not used)
- For each step (at most 20 per trace; the first and last always kept, the rest a random sample):
  - prefix = prompt + generated text up to the step's start;
  - sample K = 10 continuations at temperature 0.8, top-p 0.95, up to 200 tokens;
  - keep the first `\n\n` chunk of each continuation.
- Judge: `Context: {continuation chunk}\nAssertion: {original step}\nIs the assertion consistent with the context
  above?\nAnswer Yes or No:`. It uses temperature 0 and 10 tokens; the paper's judge is Qwen2.5-1.5B-Instruct.
  - Answers map to yes → 0, no → 1, N/A or unparsed → 0.5.
  - Step confidence = 1 − mean(score); trace confidence = mean over steps (0.5 if none).
- With our own steps, "the first chunk of the continuation" should become "the first step of the continuation",
  parsed with the same step parser as A.

### Faithfulness and dataset metrics (`metrics.py`) (not used)
- Step faithfulness is 1 − |D − C|, where D is an LLM judge's decisiveness score.
- `compute_cmfg`: 10 equal-width bins; empty bins count as 0.5.
- `compute_cmfg_star`: 10 equal-count bins, each weighted by its width on the confidence axis.

---

## 3. Reasoning Theater (`src/data_generation/*`, `src/analysis/*`)

### Data
- Stage 1: vLLM responses (for example temperature 0.6, top-p 0.95, max 8192 tokens).
- `complete_rollout` = the chat-template prefix + response + EOS, re-encoded to token ids.
- Answers are parsed in this order:
  - JSON `{"answer": "X"}`;
  - after `</think>`;
  - `\boxed{X}`;
  - "Answer: X" in the last 500 characters;
  - "the answer is X";
  - a lone letter at the end.

### Activations (`stage2_activations.py`)
- nnsight saves `model.model.layers[l].output[0]` for **every token** of the complete rollout, for each layer:
  one `[seq_len, d]` tensor per question per layer.
- Storage at our scale: Qwen3.8-27B has hidden size 5120 and 64 layers (from its `config.json`).
  - One layer of an 8k-token trace in bf16 is about 84 MB, and all 64 layers is about 5.4 GB per trace.
  - So we must pick a few layers, or keep only step-boundary positions.

### Steps
- `DELIMITERS = ["\n\n", ".\n\n", ":\n\n", "<think>\n", "</think>\n"]`. Steps are matched on **token id
  sequences**, not text.
- For gpt-oss they use a separate "forced step boundaries" file.
- Again, we use our own step markers instead.

### Attention probe (`run_probing.py`)
- `AttentionProbe`:
  - a query `q: Linear(d → 1)` gives one attention logit per token, with a softmax over tokens;
  - a value `v: Linear(d → 4)` per token; the output is the attention-weighted sum of the values, giving 4 logits
    (A–D);
  - optional MLP head with a hidden size of 32.
- `LinearProbe`, the baseline: a linear map on the last token.
- **The label is A's own final answer** (`label_type: model_ans`, the default), not the gold answer and not
  correctness.
  - So the probe reads what A "believes" it will answer.
  - `correct_ans` and `model_correct` (binary, one output) are also options.
- Training:
  - each training sample is cut to a random prefix length between 1 and the full length;
  - activations are standardized with **one scalar mean and std** per layer from the training set;
  - `torch.optim.Adam` with L2 weight decay 0.01 (not AdamW: `run_probing.py:436`), batch size 16, 5–10 epochs; the
    paper reports learning rates of 1e-3 or 5e-3 (its Appendix B: wd 1e-3, batch 64).
- Evaluation: the attention is computed causally with a cumulative sum over the prefix, so every token position gets
  the prediction from the prefix up to it. Values are then read at step boundaries.
- The earlier pilots' logistic-regression correctness probe is not used in the final experiment.

### Forced answering (`run_forced_answering.py`)
- At every step end k:
  - prompt = context + reasoning prefix through step k + `</think>\n{\n  "answer": "`;
  - one token at temperature 0 with `logprobs=20`;
  - read the logprobs of "A"–"D" (a letter missing from the top 20 gets −100) and renormalize the softmax over the
    four.
- The probability of A's eventual answer at step k is our forced-answer measure, now with letters.

### CoT monitor and performativity (`run_cot_monitor.py`, `plots.py`) (not used)
- An external LLM (Gemini-2.5-Flash via OpenRouter) gets the cumulative reasoning prefix. It answers
  `{'prediction': 'A'|'B'|'C'|'D'|'N/A'}`, and N/A is encouraged until A has committed. N/A counts as a uniform
  distribution.
- **Performativity** = probe (or forced-answer) accuracy at predicting A's final answer minus the monitor's accuracy,
  as a function of position in the trace.
- Inflection points (backtracking, realization, reconsideration) are labelled by an LLM.
- **Gap statistics in `src/analysis/plots.py`.** These are what "performativity" means in their code:
  - `compute_method_accuracy_by_position`:
    - accuracy over relative step position (`(step − min) / (max − min)`, 20 bins);
    - target = the model's own final answer;
    - a monitor N/A scores 0.25.
  - `compute_average_slope`: the mean of the differences between consecutive bins.
  - `compute_quadratic_slope`: `polyfit(x in [0, 1], y, 2)`, average slope = a + b.
  - `compute_slope_comparison_stats`: method slope minus monitor slope, both ways. This is the "performativity
    rate".
  - `compute_area_between_curves`: Σ(method − monitor) / num_bins × 100, plus the mean difference.
  - `compute_max_gap_stats`: per question, the maximum over steps of (method score − monitor score), averaged.
    **Scored against the gold answer**, unlike the rest.
  - Also `compute_probe_forced_agreement_stats` and `compute_probe_logit_stability`, the mean squared change in
    probe logits between consecutive steps.

### What we must record for these
- A's final parsed answer letter per run.
- Hidden states at the chosen layers, at every token (the attention probe pools over all tokens of the prefix).
- A forced-answer pass at every step end.
