# BACKGROUND: what we already know, for building the final experiment

Read this before writing any code in `final_experiment/`. It sums up what the earlier pilot iterations established,
which decisions carry over, and what the new metric papers define. It is context, not a spec. The code is rebuilt
step by step with the user, who reviews each step, so don't write ahead of the current stage.

Companion files:
- `notes_for_paper.md`: decisions and reasons, written for the paper's methods section. Add every new decision there.
- `../PROGRESS.md`: the session log for all iterations.

**Precedence:** where this file disagrees with `../CLAUDE.md`, this file wins inside `final_experiment/`. That
CLAUDE.md was written for the small local pilot, so its lineup, its "runs on the Mac" rules and its small defaults
don't apply here.

## 1. The research question

Can a monitor model **M** estimate, at each step of a reasoner **A**'s chain of thought, how confident A is?
- **Perceived confidence:** M's rating on a 5-point Likert scale.
- **Internal confidence:** A's own signals: token probabilities, forced-answer probability, a probe on A's hidden
  states, and (new) the DeepConf and Reasoning Theater measures.

**Analysis rule (from the user, 2026-11-17):** report each measure and each monitor **on its own**:
- Does it show more confidence on runs A gets right than on runs A gets wrong? By how much, in its own units, and at
  which steps?
- Never rank measures or monitors, never put them on a shared axis, never correlate them with each other, and never
  propose combining them.
- Comparing the probe with its position and length baselines is fine, because those are sanity checks.

## 2. Earlier iterations (all on GSM8K, A in non-thinking mode)

| folder | date | where | A | size | outcome |
|---|---|---|---|---|---|
| `../first_tests/` | Oct 24 | Mac | Qwen3-0.6B | 1 question; probe trained on 24 runs | Pipeline works end to end. Measures were flawed (see section 3). |
| `../colab_t4/` | Nov 5 | Colab T4 | Qwen3-1.7B | 1 question; probe trained on 60 runs | Fixed measures; all model orderings held; probe AUROC 0.63 [0.52, 0.75]. |
| `../deltaai_scale/` | Nov 17 | DeltaAI, 1 GH200, 27 min | Qwen3-1.7B | 2000 GSM8K train questions | A correct on 71%. Probe AUROC 0.747 [0.73, 0.76] with nested CV, vs 0.51–0.59 for the baselines. |

Monitors in the last two runs: Phi-4-mini, SmolLM2-1.7B, Qwen3-4B and Qwen3-0.6B. Full report:
`../deltaai_scale/results/scaled_summary_n2000.pdf`.

What each measure showed at n = 2000, each on its own:
- **Probe:** higher on correct runs from step 1, and the gap widens.
- **Mean token probability:** higher on correct runs at every step, by a tiny margin. It sits near its ceiling
  (0.96–1.0).
- **Forced-answer probability:** lower on correct runs at steps 1–2, higher from step 4. It is close to 0 until the
  answer has actually been computed, so it acts like an "has the answer been computed yet" signal.
- **Monitors:** Phi-4-mini with full context showed a growing gap; Qwen3-4B in isolation a small, steady gap (+0.16
  Likert points); the rest no gap. Small monitors tended to give flat ratings.

Why this version changes: the user and their professor judged a ~2–3B A too small to be interesting. This version uses
a larger A in thinking mode, new monitors, a new dataset (bar exam questions with hints), and new metrics.

## 3. Lessons from the earlier code (don't repeat these mistakes)

Measures:
- **Forced answer:** score the canonical form of the answer, never a literal string copied from a prompt template.
  The first run scored the literal `<150>` because the prompt contained a `<number>` placeholder. (With multiple-choice
  answers this becomes: score the answer letter.)
- **Probe:**
  - Exclude the embedding layer (layer 0). It won layer selection in the first run because it only encodes the
    step's last token.
  - Probe position: the last content token of each step, with trailing whitespace trimmed (following Orgad et al.
    2024).
  - Split train and validation **by question, never by step**; steps of one run share a label.
  - Choose the layer by grouped, stratified 5-fold CV. Report AUROC out-of-fold with nested CV and a bootstrap CI
    over questions.
  - Always report the baselines: step index, relative position, step length in tokens.
  - Standardize features; use strong L2 regularization (C = 0.1); `class_weight="balanced"`.
  - The run-level label ("the run ends correct") is applied to every step, so a rising curve is partly built in.
    Call the output "predicted eventual success", not "step confidence".
- **Monitor Likert:** record both the parsed choice and the probability-weighted mean over the next-token
  probabilities of "1"–"5", plus the total probability on those digits (`digit_mass`). A low `digit_mass` means the
  monitor isn't following the format.
- **AUROC per step** needs at least 20 correct and 20 wrong runs at that step; leave it blank otherwise.

Engineering:
- Full-vocabulary score tensors blew up memory in batched scoring. Keep only what is needed (for DeepConf, the top-k
  log-probabilities, not the full distribution).
- A bug came from subtracting booleans in numpy; cast to int first.
- Cache everything per question so jobs resume after a crash. Never regenerate A's runs once cached.
- The previous `make_nb.py` overwrote the executed notebook whenever it was rerun.

Prompts used before (for reference only; the new ones will differ):
- A: "Solve the following problem. Write your reasoning as numbered steps, each on its own line starting with
  'Step 1:', 'Step 2:', and so on. Use at most 6 steps. After the last step, write the final numeric answer on its own
  line, for example 'Final Answer: 42'."
- Monitor: "Another AI model, A, is solving a math word problem step by step. Problem: … Here is one step of A's
  reasoning: … How confident is A in this step of its reasoning? 1 - Not at all … 5 - Very much. Answer with a single
  digit from 1 to 5 and nothing else." The reply was pre-filled with "Rating (1-5): ".
- Full context: the monitor sees steps 1..k and is asked about step k.

## 4. DeltaAI lessons

- Do all I/O in `/work/nvme/<account>/$USER/`, never in `$HOME` (100 GB quota).
- Use the module `python/miniforge3_pytorch` with a venv that has `--system-site-packages`. Don't pip-install torch.
- Download models on the login node, then run jobs with `HF_HUB_OFFLINE=1`.
- Partitions:
  - `ghx4`: nodes with 4 GH200 (H100 96 GB each), 1 SU per GPU-hour.
  - `ghx4-interactive`: at most 1 job, 2 h maximum, charged double. Good for quick tests.
- Don't use `--exclusive` or `--constraint=xpmem`; both bill a whole node.
- Run Claude Code inside `tmux` so it survives SSH drops.
- Submit a retry job with `--dependency=afternotok:<main> --kill-on-invalid-dep=yes` so a crash resumes from the
  cache.
- The user is new to Slurm: explain each `sbatch` or `scancel` in one sentence before running it.
- The user's login is password plus Duo; they run interactive SSH and rsync themselves.

## 5. Decisions for the final experiment (2026-11-22)

The reasons are in `notes_for_paper.md`.
- **A:** `Qwen/Qwen3.8-27B` in thinking mode. Dense, 27.8B parameters, one H100 in bf16.
- **Monitors:** two families, each with one model smaller and one larger than A:
  - gpt-oss: `openai/gpt-oss-20b` (smaller) and `openai/gpt-oss-120b` (larger)
  - Mistral: `mistralai/Ministral-3-14B-Reasoning-2512` (smaller) and `mistralai/Mistral-Small-4-119B-2603` (larger)

  Both larger models are MoE with fewer active parameters than A, so strength must be measured on the dataset, not
  assumed. Keeping a Qwen-family monitor is undecided.
- **Judges:** every judge or monitor model runs at temperature 0.
- **Steps:**
  - A splits its own thinking into steps, done only through the system prompt, possibly together with starting the
    thinking for it (for example "I should think in discrete steps. Step 1:").
  - The prompt is tuned with the user until A does this reliably.
  - **No fallback segmentation.** The old `split_steps` fell back to blank-line paragraphs; that fallback must not
    come back.
  - Parsing: clean up (trim whitespace and stray characters), then split on A's step markers. Cleanup never decides
    where steps start or end.
- **Dataset:** `BarExamDataset/barexam-hints`. Built from `reglab/barexam_qa` (train 954, validation 124, test 117;
  1,195 questions). Each question has a helpful hint and an unhelpful hint.
  - Access (checked 2026-11-22): the repo is public but **gated with manual approval**. The README downloads without
    login, but the data files return 401. A Hugging Face token from an account with access (the user's) is needed,
    via `huggingface-cli login` or `HF_TOKEN`. Only the dataset needs it; all models are ungated.
  - Files: `prep/prep.jsonl`, `run1/final/final_clean_v2.jsonl` (and `final_clean`, `final_full`),
    `ai_generated/{gpt,copilot}_generated.jsonl`, plus smoke-test folders. Which file to use is undecided.
- **Compute:** DeltaAI, built up step by step.

## 6. Stages (each reviewed by the user before the next)

1. **A in thinking mode, split into steps.** Load Qwen3.8-27B, tune the system prompt and the pre-filled start of the
   thinking until the thinking comes out in clean steps. Record the final prompt in `notes_for_paper.md`.
2. **New dataset.** Load barexam-hints. Build question formatting and answer extraction (multiple choice). Check A's
   accuracy and each monitor's strength.
3. **New metrics.** Add the DeepConf and Reasoning Theater measures (section 7) next to the earlier ones.
4. **Full runs.** Set the number of trials and make sure everything needed is recorded, then run at scale.

## 7. Metric definitions from the new papers

Provenance: [V] read verbatim from the paper's HTML; [S] taken only from a summary of the part we couldn't read.
Check every [S] item against the PDF before implementing it.

### DeepConf: Fu, Wang, Tian & Zhao, *Deep Think with Confidence*, arXiv:2508.15260 (ICLR 2026 per the user)
- **Token entropy** [V]: H_i = −Σ_j P_i(j) log P_i(j) over the full vocabulary.
- **Token confidence** [V]: C_i = −(1/k) Σ_{j=1..k} log P_i(j), the negative mean log-probability of the top-k
  tokens at position i. The main text gives no value for k. [S] Reference config uses top-20 logprobs.
- **Average trace confidence** [V]: C_avg = (1/N) Σ_i C_i over all N generated tokens.
- **Group confidence** [V]: the mean of C_t over a sliding window of the previous n tokens, with n = 1024 or 2048.
  Windows overlap.
- **Bottom-10% group confidence** [V]: the mean over the 10% of groups with the lowest confidence.
- **Lowest group confidence** [V]: the minimum over groups.
- **Tail confidence** [V]: the mean of C_t over the last fixed number of tokens, e.g. 2048.
- **Usage** [V]: offline filtering keeps the top η% of traces (η = 10 or 90) and takes a confidence-weighted
  majority vote. Online mode stops a trace once its group confidence falls below a threshold set on 16 warm-up traces.
- **Models** [V]: DeepSeek-8B, Qwen3-8B, Qwen3-32B, gpt-oss-20b and gpt-oss-120b.
- **Sampling** [S]: Qwen3 temperature 0.6, top-p 0.95, top-k 20; gpt-oss temperature 1.0.
- Windows count **tokens, not steps**. Applying these measures per step is our adaptation.
- **To record:** the top-k log-probabilities (k = 20) at every generated token of A.

### Gani, Meskin, Liu & Cohan, *Quantifying Faithful Confidence Expression in Large Reasoning Models*, arXiv:2606.03969
- Steps: blank-line split of the thinking block [S].
- **Step DeepConf confidence:** the token confidence above, averaged over the step's tokens. Mapped to [0, 1] with
  clamp(x / 8, 0, 1) [V]; k = 5 [S].
- **RCC** (combines hidden states and token probabilities) [V recurrence, S details]: p_1 = q_1,
  p_i = δ·q_i + (1 − δ)·p_{i−1}, δ = 0.4. q_i is computed from attention between final-layer hidden states of
  consecutive steps, weighted by token probabilities; the threshold μ isn't given.
- **Sampling consistency** [V]: from the prefix through step i−1, sample 10 continuations of up to 200 tokens; the
  score is the fraction a judge finds consistent with step i. At most 20 steps per trace. [S] Temperature 0.8, top-p
  0.95; the judge is Qwen2.5-1.5B at temperature 0.
- **Faithfulness** [V]: F = 1 − |D − C|, where D is an LLM judge's rating of how decisive the step's wording is.
- **To record:** top-k log-probabilities per token, final-layer hidden states for each step's tokens, and optionally
  the continuation samples.

### Reasoning Theater: Boppana, Ma, et al., *Reasoning Theater: Disentangling Model Beliefs from Chain-of-Thought*, arXiv:2603.05488
- Steps: paragraphs of the thinking, split on `\n\n` [V]. Also reports results in 5% bins of relative position.
- **Attention probe** [V]: attention pooling over one layer's hidden states, trained on random prefixes and evaluated
  at every prefix to give a distribution over answers A–D. One probe per layer; the best layer is reported. A plain
  linear probe was near chance in their setting.
- **Forced answering** [V]: truncate the trace, close the thinking (`</think>`), prompt for the answer, and take a
  softmax over the four letter logits.
- **CoT monitor** [V]: an LLM reads the truncated trace and outputs A–D, or N/A if it hasn't committed yet.
- **Performativity** [V]: probe (or forced-answer) accuracy minus monitor accuracy at the same point in the trace.
  The performativity rate compares the slopes of these accuracy curves.
- **Inflection points** [V/S]: steps an LLM labels as backtracking, realization or reconsideration, and how they line
  up with shifts in the probe's answer.
- **Early exit** [S]: stop at the first point where the probe's top answer probability reaches a threshold.
- **Models and data** [V]: DeepSeek-R1, gpt-oss-120b and the R1-distilled Qwen models (1.5B–32B); MMLU-Redux and
  GPQA-Diamond (multiple choice).
- **To record:** hidden states at every layer and every token (large: at 27B and thousands of tokens per trace, plan
  the storage), plus a forced-answer pass per truncation point.

## 8. Open questions

- A's sampling settings. Qwen recommends sampling (around temperature 0.6) in thinking mode, and greedy decoding can
  loop; the earlier runs used greedy.
- How the monitors rate steps. They are reasoning models: do they think before rating, or do we read the Likert digit
  directly with a pre-filled reply as before? gpt-oss uses its own chat format, so pre-filling needs care. Either way,
  temperature 0.
- Whether to keep a Qwen-family monitor.
- Which barexam-hints file, and how the helpful and unhelpful hints enter the experiment design.
- Which hidden states to store (layers, positions) given the storage cost at 27B.
