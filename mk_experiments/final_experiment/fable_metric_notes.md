# Step 4 plan: DeepConf and Reasoning Theater confidence metrics

*The filename is fixed by CLAUDE.md. The user has no Fable credits, so this plan was written by an Opus subagent at
max effort, read-only, with a required self-review (user decision, 2026-11-22 23:58). It is saved verbatim, for
CHECK-IN 2. No metric code exists yet. What is learned and decided while building goes under "Build notes" at the
end.*

*Code citations take the form `repo/path:line`, at the commits listed in `reference_code.md`: deepconf `675529d`,
faithful_lrm `bc5fe95`, and disentangling-computation-from-cot `2b75a72` (called "RT" below). Library citations
are relative to `/work/nvme/bftu/mkaur2/cot_final/venv/lib/python3.12/site-packages/`.*

*Library versions: vLLM 0.26.0 and transformers **5.16.1**. `setup_env.sh` now pins 5.16.1, not the 5.24 in the
brief. All Qwen3.5 checks below were redone against 5.16.1.*

## 0. Summary

- **DeepConf**
  - Token confidence uses exactly the top-20 raw logprobs.
  - Per-step scores use step k's own content tokens. A's `Step N:` marker is excluded. The scores are the mean,
    the bottom-10% and lowest 32-token windows, and the mean of the last 32 tokens (tail).
  - Cumulative scores use the content tokens of steps 1..k. They are the mean and the bottom-10% and lowest
    32-token windows.
  - The 32-token window comes from our step lengths. With DeepConf's 2048-token window, 100% of steps and 97% of
    whole traces fall back to the plain mean.
- **Attention probe**
  - It follows RT's `AttentionProbe`, fed with HF residual-stream activations at every prompt and thinking token.
  - There are 8 candidate layers: the outputs of the full-attention layers 31, 35, …, 59.
  - Training follows RT's code: Adam with L2 weight decay, random prefixes, and one scalar mean and std per layer
    for standardization.
  - Nested 5-fold cross-fitting groups by question, and also by shared fact pattern. Class weights are balanced.
    The probe is read causally at each step end.
- **Forced answering**
  - The suffix is A's own reply pre-fill: `</think>` followed by `\n\nAnswer:`.
  - Letter probabilities are exact, via `logprob_token_ids`.
  - A second, RT-faithful top-20 pass counts how often a letter is missing.
- **Cost**
  - Storage is about 227 GB (8 layers, bf16).
  - All step-4 stages together take about 1.2–2.4 GPU-hours, roughly 25–45 min on the 4-GPU node.
- **Additions to A's run record before the full run:**
  - `prompt_ids`;
  - `tok_conf`, the DeepConf token confidence computed during generation (needed for the §9 check);
  - `answer_tok`, the index of the answer-letter token;
  - logprobs-mode and version metadata.
- **One user decision is needed:** a single DeepConf cap for all variants (recommended), or one cap per variant.
  Everything else is fixed by CLAUDE.md or can be decided autonomously (§10).

## 1. Measured facts this plan uses

Source: v9fp medium (90 runs) unless noted. The commands are in §11.

| quantity | value |
|---|---|
| prompt tokens, all 2,214 prompts | mean 412.4 (none 395.2, helpful 420.1, unhelpful 421.9); range 209–881 |
| thinking tokens before `</think>` | mean 839.9 (95% CI 691–989), median 604, range 241–5,806 |
| generated tokens per run | mean 845.9, median 610. Full run ≈ **1.87M**; the brief's 1.4M is the median × 2,214 |
| steps per run | mean 6.30, median 6, range 2–49 |
| tokens per step | median 76, p10 29, p25 50, p75 126, p90 270, p99 1,048, max 1,793 |
| step spans | step 1 starts at token 0 and the last step ends at `</think>` in 90/90 runs; no gaps |
| tokens at boundaries | steps 2..n start with the token `Step` (477/477). Intermediate steps end in `\n\n` (435) or `\n` (41). Last steps end in `\n` |
| token confidence (top-20) | min 3.344 (ln 20 = 2.996), median 9.69, p99 18.34. No non-finite logprob in 75,594 thinking tokens |
| `Step N:` marker | 4–5 tokens. Mean confidence 13.44 on marker tokens vs 10.06 on other tokens. Including them raises a step's mean by median 0.12, p90 0.47, max 2.05 |
| answer position | letter at `think_end_tok + 4` in 90/90. All of `" A"`–`" D"` in its top-20 in 90/90. Top-1 probability ≥ 0.99917 |
| letters | gold: D 197, C 187, B 181, A 173. A's tuning answers: C 28, A 23, B 21, D 18 |
| shared fact patterns | 159 questions share their first 300 characters with another question, in 69 groups. All gold letters are equal in only 9 of the groups |
| vLLM prefix-cache block | 784 tokens for this hybrid model ("align" mode; serve logs) |
| vLLM prefill rate | 5.1k–10.0k prompt tokens/s on one GPU during the pre-fill paired test (log of job 3661798) |

## 2. Metric 1: DeepConf

### 2.1 Token confidence
- **Formula:** C_i = −(1/20) Σ_{j=1..20} `top_lps[i, j]` for each generated thinking token i < `think_end_tok`.
- **DeepConf's code:** the offline version is the mean over vLLM's dict (`deepconf/deepconf/utils.py:41-50`). The
  online version uses exactly the top-k (`processors.py:29-34`).
- **The two coincide for us.** At T = 1 with top-k 20, the sampled token is always inside the raw top-20 (0 of
  75,594 tokens fell outside), so the dict always has exactly 20 entries.
- **Other details:**
  - We don't round; DeepConf rounds to 3 decimals at `utils.py:49`.
  - Logprobs are raw, which is vLLM's default (`vllm/config/model.py:229`); set it explicitly anyway.
  - The pre-filled rows and the reply are never read.
- **Content tokens:** step k's span `[tok_start, tok_end)` minus the tokens that overlap the `STEP_RE` match at
  `char_start`. Step 1 has no marker tokens, because its marker is in the pre-fill. `parse.STEP_RE.match(text,
  char_start)` found the marker for all 477 later steps.
- **Why exclude the marker:** its tokens are template tokens that appear in steps 2..n but not step 1. They add a
  length-dependent bias, which would confound DeepConf with step length and step index.

### 2.2 The window problem
DeepConf uses 2048-token windows and tails (`wrapper.py:80`; `utils.py:104,116`). A sequence shorter than the
window returns the plain mean (`utils.py:121-122`). Measured on content tokens:

| window w | steps that fall back to the mean | cumulative prefixes that fall back | corr(step mean, step lowest) | corr(step mean, cumulative lowest) |
|---|---|---|---|---|
| 2048 | 100% | 93.5% (96.7% of whole traces) | 1.00 | 0.79 (= cumulative mean) |
| 64 | 44.1% | 12.3% | 0.90 | 0.41 |
| **32** | **13.2%** | **3.4%** | **0.81** | **0.29** |
| 16 | 4.2% | 0.2% | 0.72 | 0.25 |

**Decision: w = 32 tokens for every windowed variant, per-step and cumulative.**
- 32 is about the 10th percentile of step length (29 tokens), so about 87% of steps hold at least one full window.
- A median step has about 72 content tokens, so 41 windows. Its bottom-10% therefore averages 4 windows and
  differs from its lowest window.
- 32 tokens is 1–2 sentences, which smooths token-level noise.
- At w = 64, the within-step variants collapse into the mean for 44% of steps.

### 2.3 Definitions
All scores apply DeepConf's rules inside the span being scored:
- windows slide with stride 1;
- the bottom count is nb = max(1, int(0.1 × number of windows)), and nb = 1 means the minimum
  (`utils.py:116-147`);
- a span shorter than w returns its plain mean;
- the tail is the last min(w, n) tokens (`utils.py:104-113`).

**Per step** (step k's content tokens only):
- `dc_mean`: the mean of C. This is DeepConf's group confidence with the step as the group. It is also Gani et
  al.'s step-level DeepConf (`faithful_lrm/experiment/deepconf.py:98-106`).
- `dc_bottom10`: the mean of the lowest 10% of 32-token window means inside the step.
- `dc_lowest`: the lowest 32-token window inside the step.
- `dc_tail`: the mean of the step's last 32 content tokens. DeepConf's online group confidence read at the step's
  last token (a trailing 32-token window; `processors.py:25,43-49`) gives the same value whenever the step has
  ≥ 32 content tokens.

**Cumulative** (content tokens of steps 1..k, concatenated: what a monitor reading steps 1..k has seen):
- `dc_cum_mean`, `dc_cum_bottom10`, `dc_cum_lowest`: DeepConf's average-trace, bottom-10% and lowest group
  confidence over the prefix. Windows may cross step boundaries. At the last step these are the trace-level scores.
- There is no cumulative tail: the most recent stretch of the prefix is step k itself, which `dc_mean` and
  `dc_tail` already cover.

**Flags and edge cases:**
- `dc_fallback` (the step has < 32 content tokens) and `dc_cum_fallback`.
- A step with no content tokens gets NaN, and these are counted.
- When 32 ≤ n < 51 content tokens, bottom-10% equals lowest (only one window falls in the bottom 10%; 15.5% of
  steps). This is DeepConf's rule, not a bug.

### 2.4 Inputs and record
- **Inputs:** from the npz, `top_lps` and `gen_ids`; from the JSON, `think_end_tok` and the step spans
  (`tok_start`, `tok_end`, `char_start`); the tokenizer, for marker detection.
- **Missing from the record:** `tok_conf` and the logprobs-mode metadata (§6).

### 2.5 Range and normalization
- **Range:** bounded below by ln 20, unbounded above.
  - The bound: mean log p_j ≤ log mean p_j ≤ log(1/20).
  - Equality holds only when the top-20 probabilities are uniform.
  - Every variant is a mean of C, so it inherits the same bound.
- **Normalization:** x_norm = clip((x − ln 20)/(cap − ln 20), 0, 1).
  - cap is the 99th percentile of `dc_mean` over all parsed steps of the main run, fixed before analysis.
- **Preview from tuning:**
  - cap ≈ 13.34.
  - Values clipped at that cap: `dc_mean` 1.1%, `dc_tail` 1.9%, the other per-step variants ≤ 0.5%, the
    cumulative variants 0%.
  - The lowest step mean is 6.55, so normalized values will span about [0.34, 1] and never approach 0. The report
    must say so, along with the fact that the cap depends on the data.

### 2.6 Tests
**Synthetic cases:**
- a uniform top-20 gives ln 20, normalized 0;
- top-20 logprobs [0, −30 × 19] give 28.5;
- a 100-token step at C = 10 with a 10-token dip at C = 4 gives mean 9.4, lowest = bottom-10% = 8.125, tail 10;
- a step of < 32 tokens gives all variants equal to the mean;
- a step of exactly 32 tokens gives a single window;
- normalization clamps at 0 and 1;
- the marker is excluded for tokenized `Step 12:` and `**Step 3:**`.

**Tuning traces** (CPU; v9fp and v9, 375 runs):
- our vectorized code equals a literal port of DeepConf's `calculate_bottom_window_confidence` and
  `calculate_tail_confidence` on every step and prefix, to 1e-9;
- the minimum C is ≥ ln 20 − 1e-4;
- only finite rows below `think_end_tok` are ever read;
- the fallback shares are about 13% per step and 3% cumulative;
- the cumulative values at the last step equal the whole-trace computation.

**Main run:** the stored `tok_conf` equals the recomputed value to within 1e-5.

## 3. Metric 2: the attention probe

### 3.1 Activations (separate HF forward pass)

**Text-only loading works in transformers 5.16.1.** Use `Qwen3_5ForCausalLM.from_pretrained(snapshot,
dtype=bfloat16)`. It works because:
- `Qwen3_5TextConfig.base_config_key = "text_config"` (`configuration_qwen3_5.py:107`);
- `PrefixChange` strips `language_model.` from the weight names (`conversion_mapping.py:978`);
- the visual and MTP weights are ignored (`modeling_qwen3_5.py:1584`).

I checked this offline on the meta device:
- the model has 851 tensors, and the checkpoint's text keys after the prefix change are the same 851, with 0
  missing and 0 unexpected;
- 348 visual and MTP keys are ignored;
- the text model has 26.90B parameters, 53.8 GB in bf16.

If real loading misbehaves, the fallback is `Qwen3_5ForConditionalGeneration` with hooks on
`model.model.language_model.layers`.

**Kernels:**
- `fla` is absent from both the venv and the module, so `chunk_gated_delta_rule` runs on its torch path
  (`modeling_qwen3_5.py:248`; `integrations/hub_kernels.py:822-865`).
- `causal_conv1d` 1.6.2.post1 is in the module's site-packages and imports cleanly, so the conv uses it
  (`modeling_qwen3_5.py:199,219`).
- `flash_attn` 2.8.3.post1 is present. The HF `kernels` package is not.
- **Pitfall:** in 5.16.1 the torch path silently drops `cu_seqlens` (`hub_kernels.py:860` filters the kwargs).
  Packed sequences would bleed into each other.
- **So:** run one sequence per forward pass, with no padding, no attention mask, causal sdpa and `use_cache=False`.
- If the torch path proves too slow, monkeypatch in vLLM's vendored kernel
  (`vllm/third_party/flash_linear_attention/ops/chunk.py`), but only after it matches the torch path numerically
  on 3 runs.

**Input:** `prompt_ids + gen_ids[:think_end_tok]`. This excludes `</think>` and the reply, so the probe can't read
the letter A writes after the thinking.

**Layers:** the output of `model.model.layers[l]` (0-based; this is `hidden_states[l+1]`; the embedding output is
never used), captured by forward hooks, for l ∈ {31, 35, 39, 43, 47, 51, 55, 59}. Reasons:
- RT found the answer decodable in the second half of the layers. These candidates span 49–94% of the depth.
- These are the full-attention layers (l % 4 == 3; checked against `layer_types`). They are where global softmax
  retrieval happens, so they are a natural pick within each 4-layer block. Layer type is not something we study.
- Eight candidates keep the nested selection affordable (160 fits) and storage near 230 GB.
- Layer 63 sits just before the final norm and unembedding, so it is left out.

**Positions:** every token. The attention probe pools over the whole prefix and trains on random prefixes.
Step-end positions alone would only support RT's `LinearProbe` on the last token, which is not the method we use.

**Dtype:** bf16, the model's dtype, as RT used. fp16 risks overflow on massive activations.

**Files:**
- One `{ACT_DIR}/{uid}_{cond}.safetensors` per run.
- It holds `L31`…`L59` as [L, 5120] bf16, plus `ids` [L] int32 for auditing.
- It also holds per-layer float64 sums and sums of squares, used for fold standardization.
- Each file is written to a temporary name and renamed when complete; existing files are skipped, so the stage
  resumes.

**Memory:** 53.8 GB of weights, plus about 10 GB of activations at the longest plausible input (~17.3k tokens).
This fits in 95.6 GiB.

### 3.2 The probe (RT `src/analysis/run_probing.py`)

**Architecture** (`37-66`):
- score a_t = w_q·x_t + b_q;
- value v_t = W_v x_t + b_v ∈ ℝ⁴;
- prefix logits z = Σ_t softmax(a)_t v_t;
- p = softmax(z).

There is no MLP head; the configs use `probe_type: attention`. Parameters are fp32 (RT uses bf16, `412-415`).

**Standardization:** one scalar mean and one scalar std over all values of the layer's training activations
(`151-153`), applied as (x − μ)/σ (`280-281`). Each fit computes them from its own training runs only. RT leaves
this off by default (`experiment_config.py:51`); the brief asks for it.

**Label:** A's final letter (`model_ans`, `283-292`). Runs with no letter are left out of fitting and scoring.

**Training:**
- Each epoch, each training run contributes one prefix of length U{1..L_r}, with L_r = prompt + thinking tokens
  (`95-100`).
- Batch 16, lr 1e-3, weight decay 0.01. These are the code defaults (`experiment_config.py:44-46`) and the example
  YAMLs (`example_analysis.yaml:24-27`).
- The optimizer is `torch.optim.Adam` with L2 weight decay, **not AdamW** (`436`).
- Loss: class-weighted cross-entropy (RT's is unweighted, `435,459`).
- 10 epochs, as in the YAMLs. The epoch with the lowest validation loss is kept (`503-511`).

**Validation loss:** class-weighted cross-entropy of the causal readout at every step end of the validation runs,
averaged within each run and then over runs. RT instead scores random validation prefixes (`429`); our version is
deterministic and matches what we report.

**Causal readout** (`595-603,611`): z_t = Σ_{s≤t} e^{a_s−M} v_s / Σ_{s≤t} e^{a_s−M}.
- We compute it in float64 and drop RT's 1e-8 epsilon. In fp32, RT's global-max form underflows to a uniform
  prediction when early scores sit more than ~87 below the maximum.
- Step k is read at position `n_prompt + tok_end_k − 1`, the last token of step k, as RT does (`771`).

### 3.3 Nested cross-fitting and leakage

**Groups:**
- The group is the uid, merged with fact-pattern clusters (questions sharing their first 300 normalized
  characters; 69 clusters, 159 questions). A question's 3 conditions are always in one fold.
- Clustering is a cheap, conservative extra. Answers within a cluster usually differ, so memorizing a fact pattern
  couldn't inflate scores anyway.
- Outer folds: `StratifiedGroupKFold(5, shuffle=True, random_state=0)`, stratified by A's final letter.

**Inner loop:** for outer fold f, each of the other 4 folds serves once as inner validation fold j.
- For each candidate layer l: fit on the folds other than f and j, and early-stop on j. This gives probe (f, l, j).
- Inner score S(f, l) = the mean over j of the validation loss. Select l*_f = argmin S.
- Fold f's prediction is the mean of the probabilities of the 4 probes (f, l*_f, j). There is no refit.
- That is 5 × 4 × 8 = 160 fits. An optional speed-up: each training set (the folds other than a and b) can be fit
  once, keeping separate best epochs for validation on a and on b. That makes it 80 fits with identical results.

**Asserted in code:**
- No group appears in more than one of train, validation and test, for any fit.
- Layer selection, early stopping, the standardization statistics and the class weights use only folds other
  than f.
- The hyperparameters, candidate layers and w = 32 are fixed before the main run.
- The DeepConf cap never touches the probe.
- Probes fit on tuning traces are never used for main-run scores.

**Shuffled-label control:** per outer fold, the same procedure on the selected layer, with letters permuted across
groups inside the training folds. Out-of-fold accuracy should be about chance.

### 3.4 Outputs, class balance, baselines

**Outputs:**
- Per step: `probe_pA`–`probe_pD`, `probe_top`, `probe_conf` (the probability on A's final letter), `probe_hit`,
  `probe_layer`, `cv_fold`.
- Per token, in the cache: [L, 4] float16, for plots (~22 MB in total).

**Class balance:** letters are close to balanced (gold 23–27%; A's tuning answers 20–31%). We use balanced
weights and stratified folds, and report per-letter recall and the distribution of predicted letters.

**Baselines:** cross-fitted on the same outer folds with multinomial `LogisticRegression(class_weight="balanced")`.
Four predictors:
- **prior:** the training-fold letter frequencies;
- **step index:** [k, log k];
- **step length:** [log n_tok, log n_tok_cum];
- **relative position:** [rel_pos].

None of these carries information about the letter, so they should sit at chance. They show the probe and
forced-answer curves are not position artifacts. Their input columns stay in the `steps` table for the analyst.

**Range:** probabilities, bounded in [0, 1]; the normalized value is the raw value. The probe measures commitment
to A's eventual answer, not correctness. Because the label is set per run, it builds a rising curve into the data
(BACKGROUND §2).

### 3.5 Tests

**CPU, synthetic (d = 64):**
- A label signal planted from a known position onwards gives out-of-fold accuracy ≈ 0.25 before that position and
  ≥ 0.95 after it.
- The causal readout equals a direct masked softmax on each prefix, to 1e-6.
- Padding and masking don't change the result.
- Folds never split a group, and clusters are respected.
- **Leak test:** perturbing fold f's activations or labels leaves every probe used for fold f bitwise unchanged.
  The statistics and class weights equal a manual computation on the training runs.
- Shuffled labels give about chance.
- Results are deterministic under fixed seeds.

**GPU, on tuning traces** (375 runs, 95 uids):
- The HF load report shows 0 missing keys.
- **Fidelity:** compute HF log-softmax at 64 random generated positions per run, applying `lm_head` at those
  positions only, never a full [L, V]. Compare against vLLM's `sampled_lp` and top-20:
  - top-1 agreement ≥ 99%;
  - median |Δ log p| < 0.02 nats;
  - a 1-token shift, used as a negative control, must fail.
- The stored `ids` match the record.
- Record the throughput.
- Run the full nested CV:
  - accuracy in the last bin ≥ 0.9, and rising with position;
  - the shuffled control ≤ 0.35;
  - log each layer's inner scores and the attention-mass diagnostics (share on prompt vs thinking tokens, share on
    position 0).

## 4. Metric 3: forced answering

### 4.1 Suffix
After step k, append `</think>` (248069) and `\n\nAnswer:` (271, 15666, 25). The next token is then `" X"`.

The prompt is `prompt_ids + gen_ids[:tok_end_k]` followed by those 4 ids, sent as a `TokensPrompt`, so nothing is
re-tokenized. RT builds strings and re-tokenizes them (`run_forced_answering.py:89-96`).

Why not RT's `</think>\n{\n  "answer": "` (`:93-96`):
1. A was told to reply "Answer: X", and its real answer was elicited with exactly this pre-fill. Every step's
   forced answer is therefore elicited the same way as A's actual answer.
2. At the last step, the forced prompt is token-for-token A's own answer context. That gives an exact test against
   the recorded answer distribution.
3. The paired test showed this pre-fill never changes the answer (180/180, p ≥ 0.9993).
4. The JSON format contradicts our system prompt.

Intermediate steps end in `\n` or `\n\n`, so `</think>` follows a newline, as it does when A ends its own thinking.

### 4.2 Exact pass (the measure)

**Request:** vLLM, greedy, `max_tokens=1`, with `logprob_token_ids=[357,417,351,414,32,33,34,35]`, i.e.
`" A"`–`" D"` and `"A"`–`"D"`.
- vLLM returns these ids' raw logprobs from the full log-softmax, plus the greedy token
  (`vllm/v1/sample/sampler.py:111-136,151-227`).
- At most 128 ids are allowed (`sampling_params.py:30-32`).
- This option can't be combined with `logprobs=20` (`:795-802`).
- The existing helper is `src/vllm_util.score_next`.

**Per letter:**
- λ_L = logsumexp(lp(`" L"`), lp(`"L"`)).
- `fa_pA`–`fa_pD` = softmax over the four λ (RT renormalizes over A–D too, `:159-172`).

**Recorded alongside:**
- `fa_letter_mass` = Σ e^{λ_L}, a format check like `digit_mass`;
- `fa_conf`, the probability on A's final letter;
- `fa_top`, `fa_hit` and `fa_greedy_id`.

RT's code keeps the last token that decodes to a given letter instead of summing them (`:118-121`). logsumexp is
the correct way to combine them.

### 4.3 RT-faithful check pass (on by default; drop it if time runs short)
- The same prompts, with `logprobs=20`, temperature 0 and `max_tokens=1` (`:49-53`).
- Letters found in the top-20 (either variant, combined with logsumexp) are kept; missing letters get −100
  (`:123-125`). Renormalizing gives `fa_rt_conf`.
- `fa_n_letters_top20` ∈ {0..4} answers §9's "how often a letter was missing".

**Engine:** A with `language_model_only=True`, prefix caching, `max_num_seqs=256`, `max_model_len=32768`, raw
logprobs. It is best run right after A's generation, on the same engines.

**Range:** bounded in [0, 1]; the normalized value is the raw value.

### 4.4 Tests
**CPU:**
- In the forced prompt, the prompt part decodes to `prompt_text`, the generated part to
  `thinking_text[:char_end_k]`, and the suffix to `</think>\n\nAnswer:`.
- Aggregation: the two variants of a letter add up; a missing letter gets 0; if all are missing, the result is NaN
  and flagged; probabilities sum to 1.

**GPU, on tuning traces** (~2,300 prompts):
- At the last step, compare with the top-20 recorded at the answer position: argmax agreement 100%, and
  |Δ p_final| < 0.01.
- Median `fa_letter_mass` > 0.99; flag any step below 0.5.
- Report the missing-letter rate.
- The exact and RT-faithful distributions agree within 1e-3 when all four letters are in the top-20.

## 5. Validity check (probe and forced answering)

**Relative position:**
- rel_pos = (k − 1)/(n − 1) when n ≥ 2, and 0.5 for one-step runs. This is RT's (step − min)/(max − min)
  (`plots.py:494-500`).
- bin = min(⌊20·rel_pos⌋, 19) (`:502`).

**Accuracy and methods:**
- Accuracy per bin is the mean of 1[top choice = A's final letter] over the step rows in that bin (`:504-507`).
  Report n per bin and a 95% bootstrap CI over questions (2,000 resamples of groups).
- Methods: probe, forced answer, the 4 baselines and the shuffled control. Also break it down by condition.

**Bins are uneven.** With a median of 6 steps, bins 0 and 19 contain every run. Bins 1, 9 and 18 contain only
2–5% of runs; at full scale that is about 90, 60 and 120 entries (projected from tuning). Only runs with many steps
reach those thin bins, so report n per bin and note the composition effect.

**Test:** synthetic hits with known per-bin rates must be recovered exactly, and the CI must cover the true rate
in at least 90% of 200 simulations.

## 6. What A's runs must record (§7 vs `tune_a.py:36-78`, `arun.py:28-70`)

| need | recorded now | before the full run |
|---|---|---|
| generated ids and text | `gen_ids` (npz); full, thinking and final text (JSON) | keep |
| top-20 ids and logprobs, and the sampled token's logprob | `top_ids` and `top_lps` (exactly 20, sorted); `sampled_lp` | keep |
| logprobs mode (raw) | only on the server's command line | **add** `logprobs_mode`, the vLLM version and `max_logprobs` to the run metadata; pass `logprobs_mode="raw_logprobs"` explicitly |
| DeepConf computed online (§9) | no | **add** `tok_conf` [N] float32 to the npz, computed from vLLM's dicts during generation |
| exact prompt ids | `n_prompt_tokens`; the ids are re-derived from `prompt_text` | **add** `prompt_ids` [P] int32 to the npz, asserted equal to the tokenized prompt |
| `</think>` position | `think_end_tok`, `n_think_tokens` | keep |
| step spans | `steps[...]` | keep; the marker end is derived at metric time |
| answer letter | `answer`, `answer_ok` | keep; **add** `answer_tok`, the letter's index (= `think_end_tok + 4`) |
| pre-fill mask, seed | `.npy` file, `seed` | keep |
| hidden states | none | new HF stage (§3.1) |

## 7. Table additions

`steps` table, one row per (uid, condition, step):

| columns | what | scope | bounded? | normalized |
|---|---|---|---|---|
| `k`, `n_steps`, `n_tok`, `n_tok_content`, `n_tok_cum`, `rel_pos`, `rel_bin` | structure; baseline features | — | — | — |
| `dc_mean`, `dc_bottom10`, `dc_lowest`, `dc_tail` | DeepConf | step k only | below only (≥ ln 20) | `*_norm` via the cap |
| `dc_cum_mean`, `dc_cum_bottom10`, `dc_cum_lowest` | DeepConf | steps 1..k | below only | `*_norm` via the cap |
| `dc_fallback`, `dc_cum_fallback` (int) | windows fell back to the mean | — | — | — |
| `probe_pA`–`probe_pD`, `probe_top`, `probe_conf`, `probe_hit`, `probe_layer`, `cv_fold` | attention probe | prompt + steps 1..k | yes, [0, 1] | `probe_conf_norm` = raw |
| `fa_pA`–`fa_pD`, `fa_top`, `fa_conf`, `fa_hit`, `fa_greedy_id` | forced answer (exact) | prompt + steps 1..k | yes, [0, 1] | `fa_conf_norm` = raw |
| `fa_letter_mass`, `fa_n_letters_top20`, `fa_rt_conf` | diagnostics | — | [0, 1], {0..4}, [0, 1] | — |

**`runs` table** adds: `answer_tok`, `n_content_tokens`, `cv_group`, `cv_fold`, `probe_layer`, `act_file`,
`n_act_tokens`.

**`run_summary.json`** gets a `metrics` block with:
- the cap, the p99 of each variant, the clipped shares, and the fallback shares at w = 32 and at w = 2048;
- the window size w and k = 20;
- the candidate layers, the layer selected in each fold, and the inner-score table;
- the probe hyperparameters and the fold file (`results/probe_folds.csv`);
- the letter distribution;
- the forced-answer suffix ids and letter ids, the missing-letter rate and letter-mass quantiles;
- the HF-vs-vLLM fidelity stats and throughput;
- the package versions and the model snapshot (`37561816…`).

**Data dictionary:** `results/columns.md` lists each measure, its scope, whether it is bounded, its range and its
normalization. Hit columns are stored as int8 (§8: cast booleans before arithmetic).

## 8. Storage and compute (main run)

**Activations:**
- 2,214 × (412.4 + 839.9) = 2,772,592 tokens.
- × 5,120 × 2 B = **28.4 GB per layer**; **227 GB for 8 layers** (211.5 GiB).
- Over the CI of the mean thinking length: 200–254 GB. Per run: 103 MB on average, 508 MB for the longest tuning
  trace.
- That is 3.3% of the 6.9 TB free. Check `df -h` and the quota first, and abort below 1 TB free.
- The tuning activations for development take 41 GB.
- Everything else (forced-answer cache ~4 MB, per-token probe outputs ~22 MB, probe weights ~16 MB, tables) is
  small.

| stage | work | GPU-min | wall time, 4 GPUs |
|---|---|---|---|
| DeepConf | 1.87M tokens, on CPU | 0 | 1–2 min |
| forced answers, exact | 13,948 prompts; ≈ 8.2M prefill tokens with 784-token cache blocks (14.4M with no cache hits) | 14–27 (worst 48) | 4–8, plus ~2 startup |
| forced answers, top-20 check | same prompts, ≈ 6.2M tokens | 10–21 | 3–6 |
| HF activations | 2.77M tokens × 48.7 GFLOP = 1.35e17 FLOP (7.5–15 GPU-min at 150–300 TFLOP/s), plus the torch GDN loop, weight loads and writing 227 GB | 15–30 | 5–10 |
| probe nested CV | 160 fits (or 80) at 10–20 s each, plus reading 227 GB (one layer stays resident in GPU memory) | 30–60 | 8–15 |
| shuffled control, baselines, bins, bootstrap | — | ~3 | ~3 |
| **total** | | **≈ 1.2–2.4 GPU-h (≤ 3.2 worst case)** | **≈ 25–45 min (≤ 1 h)** |

A's generation (~45 GPU-min) plus these stages fits well inside the deadline. Development needs about two
`ghx4-interactive` sessions, roughly 3 SU:
- **session 1, ~1 h:** forced answers, tuning activations and the fidelity checks;
- **session 2, ~30 min:** probe CV on the tuning activations.

## 9. Build plan

Build one metric at a time, and commit only when its tests pass. Log every step in `DEV_LOG.md`, and record what
was learned or decided in this file.

| step | build | tests that must pass |
|---|---|---|
| B0 | Record additions (§6) in `src/arun.py` and the generation stage | Test that a smoke record has the new fields; `tests/test_parse.py` still passes |
| B1 | `src/deepconf.py`, `tests/test_deepconf.py` (CPU) | §2.6. Then draft the windows text in `notes_for_paper.md` |
| B2 | `src/forced.py` (uses `vllm_util`), `tests/test_forced.py` | CPU tests from §4.4; GPU session 1, part a |
| B3 | `src/activations.py` | GPU session 1, part b: load report, fidelity with its negative control, file checks, throughput; extract the tuning activations; update §8 with the measured rate |
| B4 | `src/probe.py` (probe, data loader, causal readout, nested CV, baselines, shuffled control), `tests/test_probe.py` | CPU synthetic tests; GPU session 2 on the tuning activations |
| B5 | `src/validity.py` (bins, bootstrap) | Synthetic recovery test; tuning curves |
| B6 | Notebook stages and run order: generation → forced (same engines) → HF → probe CV (by layer over the 4 GPUs) | Smoke test of 10 questions × 3 conditions with its own cache; `timings.json` |
| B7 | After the main run: fix the cap, write the normalized columns, fill `notes_for_paper.md` (cap, layers, windows) | Row counts; joins; §9 checks |

## 10. Ambiguities, deviations and decisions

**Must be decided by the user:**
1. **The DeepConf cap.** CLAUDE.md says "the 99th percentile of step-level values", which reads as one cap.
   Recommended: a single cap (the p99 of `dc_mean`) applied to all 7 variants. All variants are then on one scale
   and keep their raw ordering (lowest ≤ bottom-10% ≤ mean). Per-variant caps would stretch each variant to fill
   [0, 1] and break comparisons between variants.

**Decided autonomously** (unless the user objects):

2. **Windows:** 32 tokens instead of 2048, with no cumulative tail (§2.2–2.3).
3. **Markers:** `Step N:` tokens are excluded from DeepConf (§2.1).
4. **Forced-answer suffix:** `</think>\n\nAnswer:` instead of RT's JSON (§4.1). The letter probabilities are exact
   and combined with logsumexp; RT's top-20 method is kept as a check.
5. **Probe input:** the probe sees prompt + thinking only. RT's sequence also includes the answer and EOS
   (`stage2_activations.py:105-125`), which would let the probe read the letter directly.
6. **Probe hyperparameters follow RT's code**, which is the rule in `reference_code.md`: Adam with L2, batch 16,
   lr 1e-3, wd 0.01, 10 epochs.
   - `reference_code.md` is wrong to say AdamW; fix it.
   - The paper's Appendix B (checked on arXiv) uses lr 1e-3, wd 1e-3, batch 64 and 20 epochs for R1-671B, and 10
     epochs with normalization for gpt-oss.
7. **Probe fitting details:**
   - the validation loss is taken at step ends;
   - parameters are fp32 and the readout is float64;
   - class weights are balanced (CLAUDE.md §8);
   - folds also group by fact-pattern cluster;
   - each outer fold's prediction is the ensemble of its 4 inner probes.
8. **Layer selection is nested.** The paper reports "the best-performing layer" and states no validation set, i.e.
   it was chosen on test.
9. **Bin accuracy is micro-averaged** within bins, as in `plots.py`, with a bootstrap over questions. The paper's
   overall metric is macro over questions; inside a bin the two nearly coincide.

**Corrections to the brief:**

10. Generated tokens are about 1.87M (mean-based), not 1.4M.
11. The venv's transformers is 5.16.1, not 5.24.

## 11. Self-review

**What I checked:**
1. **Every formula against the actual code**, not `reference_code.md`. The file:line references above come from
   re-reading the RT, deepconf, faithful_lrm, transformers 5.16.1 and vLLM 0.26 sources.
2. **Every quoted number, re-measured with read-only commands.** They all ran as `cd final_experiment && source
   scripts/env.sh && python -B -c ...` over `cache/tuning/{v9fp,v9}_medium_16384`:
   - lengths and steps from the JSON records;
   - prompt tokens, by tokenizing all 2,214 prompts with `src/prompts.a_prompt_text` on the cached dataset file;
   - C from `top_lps[:think_end_tok]`;
   - the window table, using a port of DeepConf's rules;
   - the forced-answer costs with 784-token blocks;
   - the letters at the answer position;
   - bin occupancy;
   - duplicate and fact-pattern counts;
   - key coverage for `Qwen3_5ForCausalLM` on the meta device.
3. **Recorded fields** against `tune_a.py` and `arun.py` (§6).
4. **Leakage** through uid, condition, layer selection, early stopping, standardization, class weights,
   hyperparameters and the cap (§3.3).
5. **Arithmetic, done twice:**
   - storage: 28.39 GB per layer, 227.1 GB in total;
   - parameters from the config: 17.11B MLP + 1.68B full attention + 5.56B GDN = 24.35B in the body, and 26.90B
     with the embeddings and head, which matches the meta-device count;
   - FLOPs: 1.35e17;
   - forced-answer tokens: 8.2M and 6.2M.

**What I corrected after checking:**
- **transformers changed mid-review** from 5.24 to 5.16.1. I re-verified loading and kernels, and found the silent
  `cu_seqlens` drop, so sequences are never packed.
- **1.87M, not 1.4M, generated tokens.**
- **Optimizer:** RT uses Adam, not AdamW, and the paper's values differ from the code's.
- **Letter aggregation:** RT overwrites token variants instead of summing them.
- **Forced-answer cost:** the 784-token prefix-cache granularity raises it from an ideal 2.8M to 8.2M tokens.
- **Marker bias:** found it and excluded marker tokens.
- **Fact-pattern clusters:** found them and added grouping by cluster.
- **Training prefixes:** I first considered limiting them to the thinking, then went back to RT's uniform sampling
  over all positions.
- **Cumulative tail:** dropped as redundant.

**Remaining uncertainty:**
- **Unmeasured until a GPU session:** there is no GPU on the login node, so real weight loading, HF-vs-vLLM
  fidelity, the speed of the torch GDN path and the vLLM prefill rate are all estimates.
- **Thinking-length mean:** uncertain by ±18%, so storage could be 200–254 GB.
- **Letter mass mid-trace:** whether intermediate-step forced answers put their mass on letters is expected but not
  yet measured.
- **Probe hyperparameters:** RT's defaults were not tuned for training sets of about 1.3k runs.
- **Thin bins:** bins 1, 9 and 18 will have about 60–120 entries.
- **Window size:** w = 32 is a judgment call; the alternatives are tabulated in §2.2.

## Build notes
*(Added during implementation: what was learned and decided while building each metric.)*

*Built by an Opus subagent at max effort (user decision; no Fable credits), 2026-11-23 from 00:51 CST. Each metric
was tested before the next was relied on. All numbers below were measured, not estimated, unless marked.*

### B1: DeepConf (`src/deepconf.py`, `tests/test_deepconf.py`)
**API**
- `token_conf(top_lps) -> C` (float64, -mean of the top-20); `span_scores(c, w=32)`; `prefix_scores(c_all, ends)`.
- `run_steps(tok, rec, z) -> [row per step]`; `steps_frame(tok, cache_dir, items) -> DataFrame` keyed by
  (uid, condition, step) with `step` (0-based), `k` (1-based), `n_steps`, `n_tok`, `n_tok_content`,
  `n_marker_tok`, `n_tok_cum`, `n_tok_content_cum`, the 7 variants and `dc_fallback` / `dc_cum_fallback` (int).
- `fix_cap(df)` (p99 of `dc_mean`, numpy linear interpolation), `add_normalized(df, cap)` (adds the 7 `*_norm`
  columns with ONE cap), `cap_report(df, cap)` (for `run_summary.json`), `check_tok_conf(z, mask)` (section 9).
- Literal ports of DeepConf's `calculate_bottom_window_confidence` / `calculate_tail_confidence` live in the module
  for the tests only.

**Tests: 14 pass** (`pytest tests/test_deepconf.py`, CPU, 34 s). Synthetic: uniform top-20 = ln 20 (norm 0); [0, -30 x 19]
= 28.5; the 100-token step with a 10-token dip gives mean 9.4, lowest = bottom-10% = 8.125, tail 10; < 32 tokens all
variants = mean; exactly 32 tokens = one window; the nb = max(1, int(0.1 n)) rule (51 tokens -> mean of 2 windows,
50 -> the minimum); normalization clamps at 0 and 1 and keeps NaN; the marker is excluded for `Step 12:`,
`**Step 3:**`, `### Step 4.` and an inline `... facts. Step 2:`. Tuning traces (375 runs = v9fp 90 + v9 285, 2,302
steps): the vectorized scores equal the literal DeepConf port on every step and every prefix to 1e-9; the cumulative
scores at the last step equal the whole-trace computation; only finite rows below `think_end_tok` are read; min C =
3.3439 >= ln 20 = 2.9957; every step after the first had its marker found (0 misses).

**Measured on the tuning traces** (`results/step4_dev/deepconf_tuning.json`):

| | v9fp (90 runs, 567 steps) | v9 (285 runs, 1,735 steps) |
|---|---|---|
| fallback to the mean at w = 32: per step / cumulative | 13.2% / 3.4% | 12.4% / 3.5% |
| fallback at DeepConf's w = 2048: per step / cumulative | 100% / 93.5% | 99.5% / 98.3% |
| marker tokens per later step | 4-5, mean 4.10 | 4-5, mean 4.05 |
| corr(dc_mean, dc_lowest); corr(dc_mean, dc_cum_lowest) | 0.81; 0.29 | 0.79; 0.38 |
| cap preview (p99 of dc_mean) | 13.345 | 13.414 |
| clipped at the cap: dc_mean / dc_tail / dc_bottom10, dc_lowest / cumulative | 1.1% / 1.9% / 0.5% / 0% | 1.0% / 3.1% / 0.5% / 0% |
| lowest step dc_mean -> normalized | 5.96 -> 0.29 | 4.84 -> 0.18 |

- **Correction to plan section 2.5:** the lowest step mean is 5.96 on v9fp (not 6.55), so normalized values span
  about [0.29, 1] there ([0.18, 1] on v9). The plan's 6.55 most likely included the marker tokens, which are
  excluded here. The report should still say that normalized DeepConf never approaches 0 and depends on the cap.
- Nothing else in the plan's DeepConf section needed changing.

**Draft text for `notes_for_paper.md` ("How DeepConf windows were adapted")** — not pasted there by me, because
the coordinator owns that file:
> DeepConf's window scores use 2,048-token windows; on our traces every step and 94-98% of whole traces are shorter
> than that, so every windowed score would fall back to the plain mean. We therefore use 32-token windows
> (about the 10th percentile of step length) with DeepConf's own rules inside the span being scored: stride-1
> windows, the bottom-10% score is the mean of the lowest max(1, int(0.1 n_windows)) window means, a span shorter
> than the window returns its mean, and the tail is the last 32 tokens. Per step we report the step mean (DeepConf's
> group confidence with the step as the group), bottom-10%, lowest window and tail over the step's own tokens; and
> cumulative mean, bottom-10% and lowest window over steps 1..k (windows may cross step boundaries; at the last step
> these are DeepConf's trace-level scores). A's `Step N:` marker tokens are excluded, since only steps 2..n have
> them. At w = 32, 13% of steps and 3% of prefixes fall back to the mean.

### B5: validity bins (`src/validity.py`, `tests/test_validity.py`)
**API**
- `rel_pos(k0, n)`, `rel_bin(rp)`: RT's (step - min)/(max - min) (0.5 for one-step runs) and min(int(20 rel), 19).
- `structure_rows(rec)` / `structure_frame(cache_dir, items)`: the steps table's structure columns (`step`, `k`,
  `n_steps`, `n_tok`, `n_tok_cum`, `rel_pos`, `rel_bin`, plus `answer`, `is_correct`, `negative_type`); also the
  baseline features.
- `bin_accuracy(df, hit_col, group_col="uid", n_boot=2000)`: micro accuracy per bin, `n` (step rows), `n_groups`
  (questions with a row in the bin) and a 95% percentile bootstrap CI that resamples questions with replacement
  (vectorized: resample weights [n_boot, G] @ per-question hit and count tables). NA hits are dropped; booleans and
  nullable ints are cast to int before arithmetic.
- `accuracy_table(df, {method: hit_col}, by=None|"condition")`: the long table for all methods.

**Tests: 6 pass** (CPU, 3 s): the bins equal RT's formula for n = 1..59 steps; known per-bin rates are recovered
exactly (and identical questions give a zero-width CI); NA hits and empty bins; bootstrap coverage of the true rate
over 200 simulations (80 questions, 1-3 rows per bin): min 0.920, mean 0.944 per bin (required >= 0.90).

### B4 (CPU part): the attention probe (`src/probe.py`, `tests/test_probe.py`)
**Tests: 10 pass** (synthetic, d = 64, 180 runs in 60 uids paired into 30 fact-pattern groups; lr 1e-2 so the toy
problem trains in 10 epochs; everything else is the main-run code path):
- the causal readout equals a direct masked softmax on every prefix (1e-10) and doesn't underflow with scores 2,000
  apart (RT's fp32 global-max form would);
- batched, padded prefix logits equal one-at-a-time logits and the causal readout at the prefix end (1e-5);
- folds never split a group or a question's conditions;
- `group_map` merges questions that share their first 300 lowercased, whitespace-collapsed characters (on the
  dataset: 69 clusters, 159 questions, the plan's numbers);
- standardization stats and class weights equal a manual computation on the training runs; `balanced_weights`
  equals sklearn's `compute_class_weight("balanced")`;
- identical results under a fixed seed;
- planted signal from the middle of the thinking: out-of-fold accuracy 0.241 before it, 1.000 after it; the signal
  layer is selected over a noise layer in every outer fold; shuffled-label control 0.238;
- **leak test:** perturbing fold f's activations (noise x 5) and labels leaves all four probes (f, l, j) bitwise
  unchanged (W, b, mu, sd), while a probe that trained on fold f changes.
