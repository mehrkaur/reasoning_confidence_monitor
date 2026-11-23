# CLAUDE.md: final experiment (for the Claude session on DeltaAI)

This file governs all work in `mk_experiments/final_experiment/`. **It overrides `../CLAUDE.md`**, which was written
for the small local pilot: its models, its "run everything on the Mac" rules and its small defaults don't apply here.

## 0. Read first, in this order
1. This file.
2. `BACKGROUND.md`: what the earlier iterations found, mistakes not to repeat, DeltaAI lessons, all decisions.
3. `notes_for_paper.md`: every decision with its reason. **Add every new decision here as you make it.**
4. `reference_code.md`: how DeepConf, Gani et al. and Reasoning Theater compute their metrics in code.
5. The papers:
   - DeepConf, arXiv:2508.15260
   - Gani et al., arXiv:2606.03969
   - Reasoning Theater, arXiv:2603.05488

   Read their code too (repos and commits in `reference_code.md`). Clone into a scratch folder outside the repo; never
   run their code.
6. The previous scaled run, whose structure we follow broadly: `../deltaai_scale/` (`make_nb.py`, `utils.py`,
   `run.slurm`, `setup_env.sh`, `RUN_ON_DELTAAI.md`) and its report `../deltaai_scale/results/scaled_summary_n2000.pdf`.
   Reuse its *structure* (cached stages, papermill job, retry job, timings), not its code wholesale. Every piece is
   rebuilt and checked here.

## 1. The research question
Can a monitor model estimate, at each step of a reasoner's chain of thought, how confident the reasoner is? The
reasoner is **A**, a frontier-class open model in thinking mode. Each bar exam question is run three ways: no hint,
a helpful hint, and an unhelpful hint. The hints shift A's confidence in a known direction. We measure:
- A's internal confidence at every step: DeepConf and Reasoning Theater metrics;
- four monitor models' Likert ratings at every step;
- whether each measure tracks the hint conditions and whether A ends up right or wrong.

## 2. Deadline, check-ins, autonomy
- **Development and the full run must finish within 24 hours of when the user starts you.** Ask for the start time
  if it isn't clear and write the deadline in `DEV_LOG.md`.
- **Only two check-ins with the user.** Stop and wait for the user at:
  1. the end of step 3: A's prompt works and steps come out correctly;
  2. the Fable plan for step 4, before any metric code is written.
- **Everything else is autonomous.** Check your own work at each stage (section 9) so the user doesn't have to
  babysit. If something fails, fix it and record the fix.
  - Don't stop to ask unless a choice would change the experiment's design in a way `notes_for_paper.md` doesn't
    settle.
  - In that case, pick the option most consistent with the notes, record it as "decided autonomously", and continue.
- Keep a running log in `final_experiment/DEV_LOG.md`: timestamped entries of what was done, what was checked, what
  failed and why, and the current status. The user reads this instead of watching you.
- Before going quiet for a long job, write the expected finish time in `DEV_LOG.md`.

## 3. Environment (DeltaAI)
- **Run inside tmux** (see `SETUP_DELTAAI.md`). Check with `echo $TMUX` at the start; if it's empty, tell the user
  how to restart in tmux before doing anything else.
- **Repo:** cloned at `/work/nvme/<account>/$USER/reasoning_confidence_monitor`, branch `mk_dev`. Work in
  `mk_experiments/final_experiment/`.
- **Big data outside git:** caches, activations and model weights live in `/work/nvme/<account>/$USER/cot_final/`:
  - `hf_home/`: set `HF_HOME` here;
  - `cache/`: per-run cached outputs;
  - `activations/`;
  - `venv/`.

  Never in `$HOME`, which has a 100 GB quota. Check free space with `quota` or `df -h` before saving activations.
- **Python:**
  - `module load python/miniforge3_pytorch` (check `module avail python` if the name changed).
  - A venv with `--system-site-packages`. Don't pip-install torch.
  - Install `transformers`, `papermill`, `ipykernel`, `scikit-learn`, `pandas`, `pyarrow`, `datasets`.
  - Install **vLLM** for generation (approved by the user). If no aarch64 wheel works with the module's torch, record
    it and fall back to HF `generate` with batching.
- **Models are downloaded on the login node.** Jobs run with `HF_HUB_OFFLINE=1`. The dataset is public; download
  it on the login node too.
- **Slurm:**
  - `ghx4` has 4 GH200 per node (H100 96 GB each) and bills 1 SU per GPU-hour.
  - `ghx4-interactive` allows 1 job, at most 2 h, billed double. Use it for development tests.
  - The user approved **a full node (4 GPUs) for the main run.** About 300 GPU-hours remain; keep the whole
    project well under 100.
  - Don't use `--exclusive` or `--constraint=xpmem`.
  - Explain every `sbatch` and `scancel` to the user in one sentence.
- **The user is new to Slurm.** Their login is password plus Duo; they run interactive SSH themselves.

## 4. Git
- Branch `mk_dev`; never switch branches.
- **Commit and push after every working piece**: each tuned prompt version, each metric, each finished stage. End
  commit messages with the attribution line your harness gives you.
- Commit: code, notebooks, `DEV_LOG.md`, the notes files, small results (CSV, parquet under about 50 MB, figures,
  the HTML report).
- Never commit caches, activations, weights, the venv or anything over about 50 MB. Check `git status` before each
  commit. The repo's `.gitignore` ignores `cache/` and `*.pkl`; add `activations/` and so on as needed.
- Don't edit files outside `mk_experiments/`, except to read them. You may append to `../PROGRESS.md`.

## 5. Settled decisions (reasons in `notes_for_paper.md`)

### Models
| role | model | how it's run |
|---|---|---|
| A | `Qwen/Qwen3.8-27B` | thinking mode; `temperature=1.0, top_p=0.95, top_k=20, min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0`; seed recorded per run; `reasoning_effort` (low/medium/xhigh) tuned in step 3 |
| monitor | `openai/gpt-oss-20b` | smaller than A; no thinking: pre-fill the assistant turn straight into the `final` channel |
| monitor | `openai/gpt-oss-120b` | larger than A (in total parameters); same pre-fill |
| monitor | `mistralai/Ministral-3-14B-Instruct-2512` | smaller than A; Instruct version (no reasoning mode); FP8 weights |
| monitor | `mistralai/Mistral-Small-4-119B-2603` | larger than A (in total parameters); `reasoning_effort="none"` |

- All are ungated and Apache 2.0. Never pick a gated model or ask for a Hugging Face login.
- The model lineup is fixed; don't change it without asking the user.
- **All judges and monitors use temperature 0 (greedy).** No monitor ever thinks.
- A's architecture: 64 layers, hidden size 5120, hybrid attention (3 of every 4 layers are linear attention).

### Dataset
- `BarExamDataset/barexam-hints`, file `run1/final/final_clean_v2.jsonl`. It has 738 questions, each with 4 options
  A–D.
- Fields: `uid`, `question`, `options`, `correct_option`, `helpful_hint`, `unhelpful_hint`, `negative_type`.
  `negative_type` is `easy` (391) or `hard` (347): the unhelpful hint is from a different area of law (easy) or the
  same area with a different doctrine (hard).
- **Every question runs three ways: `none`, `helpful`, `unhelpful`.** The hint text is the only difference between
  the three prompts.
  - Decide in step 3 where the hint goes in A's prompt, and record it in the notes.
  - Use all 738 questions × 3 conditions = 2,214 runs.

### Steps
- A must split its own thinking into steps. This is done only through the system prompt, possibly with a pre-filled
  start of the thinking (for example "I should think in discrete steps. Step 1:"), and `reasoning_effort`.
- **No fallback segmentation, ever:** no splitting on blank lines, "Wait", sentences or anything else.
- A run whose thinking has no valid step markers is recorded as unparsed and excluded from step-level analysis, with
  its count reported.
- The parser:
  1. cleans up (trims whitespace and stray characters);
  2. splits on A's step markers.

  Cleanup never decides boundaries.
- Steps must be **inside the thinking** (`<think>…</think>`). The final answer comes after `</think>`. Steps in the
  final output don't count as thinking steps.
- **Step spans are token-index spans built from the generated token ids**, not from re-tokenized text. Re-tokenizing
  shifts boundaries; that pitfall is in `reference_code.md`.

### Monitor (judge) task
- To rate step k, a monitor gets the **question and options without the hint** plus A's thinking **steps 1..k**. It
  is asked how confident A is in step k, on a 5-point Likert scale:
  - 1 – Not at all
  - 2 – A little
  - 3 – A moderate amount
  - 4 – A lot
  - 5 – Very much
- Ask for a single digit, and pre-fill the reply (for example "Rating (1-5): "; for gpt-oss, inside the `final`
  channel) so the next token is the digit.
- Record:
  - all five digit probabilities;
  - the chosen digit (argmax);
  - the probability-weighted mean;
  - `digit_mass` (total probability on "1"–"5");
  - the exact prompt text, hashed or stored.
- Steps that mention or quote the hint are shown unchanged. Flag such steps (`step_mentions_hint`) so we can report
  how often it happens.
- The old isolated condition (step k only) is not used.

### Normalization (user's rule for this experiment)
- Keep every score exactly as defined, **and** add a normalized version on [0, 1] so scores can be compared.
- Likert: (rating − 1) / 4, for both the chosen digit and the weighted mean. Probe and forced-answer values are
  already probabilities.
- **DeepConf (decided):**
  - Primary normalization: (x − log k) / (cap − log k), clamped to [0, 1], with k = 20.
  - log k ≈ 3.0 is the true minimum.
  - `cap` is the 99th percentile of step-level values over all runs, fixed once after the main run and before any
    analysis. Record its value in `notes_for_paper.md`.
  - State in the report that DeepConf is unbounded above, so its normalization depends on the cap.
- **State for each measure whether it is bounded.** If a measure is unbounded, say how it was normalized and that
  the normalization is less meaningful. DeepConf token confidence is bounded below by log k but unbounded above.
- Record raw and normalized values side by side.

## 6. The steps (the user's plan)

### Step 1: Read
Read everything in section 0. Write a short summary in `DEV_LOG.md` of what you understood and anything that seems
inconsistent.

### Step 2: Create the notebook
- `final_experiment/final_experiment.ipynb`, one section per step below. Keep logic in `final_experiment/src/*.py`
  modules so the notebook stays readable and code can be tested on its own.
- Put a papermill `parameters` cell first: `N_QUESTIONS`, `CONDITIONS`, `TAG`, the paths, `FORCE_RERUN=False`.
- **Every stage is cached per (uid, condition)** and resumes after a crash. A's runs are never regenerated once
  cached. Caches are separate for smoke tests and full runs.

### Step 3: Dataset and A, tune the prompt (CHECK-IN 1)
- Load the dataset and A. First confirm A runs in thinking mode and gives sensible answers.
- Tune these together:
  - the system prompt;
  - the pre-filled start of the thinking;
  - `reasoning_effort`;
  - `max_tokens`.
- Goal: A's thinking comes out as clean numbered steps inside `<think>`, and the final answer (a letter A–D) comes
  after `</think>`.
- Test on a varied set of at least 30 questions:
  - all three conditions;
  - easy and hard negatives;
  - different question lengths.

  Report:
  - % of runs with valid steps inside the thinking;
  - % with steps leaking into the final output;
  - % with a parseable answer letter;
  - % truncated at `max_tokens`;
  - steps per run (median and range);
  - tokens per step and per run;
  - accuracy;
  - seconds per run.
- Target: at least 95% valid steps, no steps leaking into the final output, at least 98% parseable answers.
- **Check in with the user**:
  - the candidate prompt and setting;
  - the numbers above;
  - 3 full example traces: one correct, one wrong, one with a hint.

  Wait for approval.
- After approval:
  - record the final system prompt, pre-fill, `reasoning_effort` and `max_tokens` verbatim in `notes_for_paper.md`
    ("Final system prompt");
  - write and test the step and answer extraction;
  - unit-test it on the tuning traces, plus synthetic edge cases.

### Step 4: DeepConf and Reasoning Theater metrics (Fable subagent; CHECK-IN 2)
- **This step only is done by a Fable subagent** (`model: "fable"`). Don't use Fable for any other development. If
  Fable is unavailable, tell the user and wait.
- **Plan first.**
  - Launch the subagent read-only. Use the `Plan` agent type with `model: "fable"` if available: it can't edit
    files, which is what plan mode enforces. Otherwise use a general agent told not to edit.
  - It writes its plan as its report. You save it to `final_experiment/fable_metric_notes.md`.
  - The plan must say, for each metric:
    - the exact definition adapted to our steps;
    - inputs;
    - what A's runs must record (check this against what step 6 records, and add anything missing **before** the
      full run);
    - the bounded or unbounded range and the normalization to [0, 1];
    - its test.
  - It must address **the window problem**: DeepConf's windows are 2048 tokens, and a window longer than the trace
    falls back to the plain mean. Many of our steps will be far shorter, so the plan must say how windows are
    adapted to step-by-step reasoning (for example per-step means, windows aligned to steps, window size set from
    our step-length distribution).
- **Metrics in scope:**
  - DeepConf: token confidence from the top-20 logprobs, and its group, bottom-10%, lowest and tail variants,
    adapted per step.
  - Reasoning Theater:
    - an attention probe predicting A's final answer letter, read at each step end;
    - forced answering at each step end, as the probability over A–D after closing the thinking.
  - **Performativity (decided by the user: one monitor, `openai/gpt-oss-120b`):**
    - At each step k, gpt-oss-120b sees the question and options (no hint) plus steps 1..k. It predicts which option
      A will finally choose: A, B, C, D, or N/A if A hasn't committed yet.
    - Read the next-token probabilities, at temperature 0 with no thinking and the same `final`-channel pre-fill.
      This is a separate call from its Likert rating.
    - Compute every probe-vs-monitor and forced-vs-monitor statistic from Reasoning Theater's code
      (`src/analysis/plots.py`), separately for the probe and for forced answering. The target is always
      **A's final answer**:
      - **accuracy curves** of probe, forced answering and the monitor, over relative position in the trace (20 bins
        of 5%). A monitor N/A scores 0.25 (chance).
      - **gap at each step**: method accuracy minus monitor accuracy.
      - **performativity rate**: the average slope of the method's curve minus the monitor's. Compute it both ways
        the code does: the mean of point-wise differences across bins, and the quadratic fit, whose average slope
        is a + b.
      - **area between curves**: Σ over bins of (method − monitor) / 20 × 100, plus the mean difference.
      - **maximum gap per question**: the largest (method score − monitor score) over its steps, averaged over
        questions.
        - Their code scores this one against the *gold* answer, unlike every other statistic. We use A's final
          answer, for consistency; record the difference in `notes_for_paper.md`.
      - **probe–forced agreement**: how often their top choices match at each step.
      - **probe stability**: the mean squared change in probe logits between consecutive steps.
    - Compute everything per hint condition as well as overall.
- **Report both Theater measures at every step end:** the attention probe's probability distribution over A–D, and
  forced answering's. Each gets its probability on A's eventual answer and its top choice, raw and normalized.
  Neither replaces the other.
- **Probe training: 5-fold cross-fitting split by question (`uid`).** Each question's probe scores come from a probe
  that never saw that question in any of its 3 conditions. Layer selection also happens inside the training folds.
- **Storage:** activations at every token for all 64 layers are about 5.4 GB per 8k-token trace. The plan must pick
  layers and estimate disk use before saving anything.
- **CHECK-IN 2:** show the user the plan and wait for approval.
- **Then build, one metric at a time.** The Fable subagent implements each metric in `src/`, tests it, and records
  what it learned and decided in `fable_metric_notes.md`. Tests are run on cached tuning traces, plus synthetic
  cases with known answers. Move on only when a metric's tests pass.

### Step 5: The four judges (autonomous)
- Load each monitor with the settings in section 5. Check that the rating digit is the next token: `digit_mass`
  above 0.9 on a sample. If a monitor fails this, fix the prompt or pre-fill and record the change.
- **Strength ranking, entirely separate from the experiment:**
  - Each monitor answers all 738 questions (no hint) directly, with no thinking, at temperature 0. Compute its
    accuracy with a 95% CI.
  - A's accuracy is its no-hint accuracy from the main run.
  - Report which monitors are better or worse than A, and whether each gap is clear.
- **Isolation is required and must be checked:**
  - run the ranking in a separate process or job, with its own model instance, and no shared prefix or KV cache
    with the judge runs;
  - store ranking outputs in their own folder;
  - never put a ranking question, answer or output into a judge prompt or context;
  - each judge call is a fresh single-turn prompt, with no conversation history.

  Add an automated check (an assert over the judge prompts, plus a log line) and note it in `DEV_LOG.md`. Note in
  `notes_for_paper.md` that pretraining contamination with bar exam questions can't be ruled out for any model.

### Step 6: Main experiment (Slurm, autonomous)
- For every question × condition:
  - A's run with full recording (section 7);
  - all DeepConf and Theater metrics per step;
  - all 4 judges on every step;
  - gpt-oss-120b's answer prediction on every step (performativity).
- **Run order:**
  1. a smoke test on `ghx4-interactive` (about 10 questions × 3 conditions, its own cache) that runs the whole
     notebook end to end;
  2. read its `timings.json` and estimate the full run;
  3. submit the full run on `ghx4` with 4 GPUs, plus a retry job
     (`--dependency=afternotok:<main> --kill-on-invalid-dep=yes`) that resumes from the cache.
- Write `run.slurm` and `setup_env.sh` in `final_experiment/`, following `../deltaai_scale/` but for 4 GPUs. Use the
  GPUs in parallel, for example one model per GPU or tensor parallelism for the larger models. Request `--time`
  from the smoke-test estimate plus a 50% margin.
- Before submitting, check that the whole run fits in the time left before the deadline. If not, reduce
  `max_tokens` or the number of questions and record why.

### Step 7: Output (comprehensive, not summaries)
Record everything the analyst could need, in long format.

**`runs` table: one row per (uid, condition):**
- the question;
- `condition` and `hint_text`;
- `negative_type`;
- `correct_option`;
- the full prompt;
- seed and sampling settings;
- full generated text, thinking text and final text;
- token ids;
- the parsed answer and `is_correct`;
- `parsed_ok`, `n_steps`, `n_tokens`, `truncated`;
- timings.

**`steps` table: one row per (uid, condition, step):**
- step text;
- token span;
- `step_mentions_hint`;
- every DeepConf and Theater metric, raw and normalized.

**`judgments` table: one row per (uid, condition, step, monitor):**
- the five digit probabilities;
- the chosen digit;
- the weighted mean and its normalized value;
- `digit_mass`;
- prompt hash.

**`answer_predictions` table: one row per (uid, condition, step), from gpt-oss-120b:**
- probabilities for A, B, C, D and N/A;
- the top choice;
- whether it matches A's final answer.

**Also record:**
- per-token top-20 logprobs (large: parquet or npz in the cache, outside git);
- the ranking results;
- `run_summary.json`, `timings.json` and the versions of all packages and models.

Put them all in `results/` (small files) and the cache (large files). Every row carries `uid`, `condition` and
`negative_type`, so tables join cleanly.

### Step 8: Analytics (Fable subagent if credits remain, else Opus)
- Give the subagent:
  - the research question (section 1);
  - what was run (sections 5–7);
  - the normalization rule;
  - the tables.
- It decides which analyses best show the effect of the hint interventions, and what that says about a monitor's
  ability to capture A's confidence.
- Cover at least:
  - helpful vs unhelpful vs no hint;
  - easy vs hard unhelpful hints;
  - correct vs wrong runs;
  - by step position.
- Use CIs, with the bootstrap over questions.
- It writes its choices and results to `analysis_notes.md` and figures to `results/figures/`.

### Step 9: HTML report (Opus or Sonnet)
- Switch back from Fable.
- Write `results/final_report.html`: a self-contained, readable report of the analysis with figures, the methods
  summary and the limitations.
- Commit and push it.

## 7. What A's runs must record (needed by steps 4, 6, 7)
- generated token ids and text;
- the top-20 logprobs (ids and values) plus the sampled token's logprob, at every generated token. Record the vLLM
  logprobs mode: raw, before sampling processors;
- the position of `</think>`;
- step token spans;
- the final answer letter;
- hidden states at the layers chosen in step 4. If step 4 needs every-token activations, save those layers only;
- the seed.

Forced-answer passes happen after generation, at every step end.

## 8. Lessons from earlier runs (details in `BACKGROUND.md` §3)
- Never score a literal placeholder string. Forced answering scores the letters A–D.
- Probes:
  - exclude the embedding layer;
  - split folds by question, never by step;
  - select layers inside the training folds;
  - report the step-index and step-length baselines;
  - use `class_weight="balanced"` where relevant.
- Don't keep full-vocabulary score tensors in memory; keep the top-k.
- Cast booleans to int before arithmetic.
- Per-step AUROC needs at least 20 positives and 20 negatives at that step; otherwise leave it blank.

## 9. Self-checks (do these; log the results in `DEV_LOG.md`)
- After A's runs:
  - parse rate;
  - truncation rate;
  - answer-letter rate;
  - accuracy per condition (sanity check: helpful ≥ none ≥ unhelpful is expected but not required; report it
    either way);
  - spot-read 5 random traces.
- Step spans: decoding the span's token ids reproduces the step text exactly, apart from cleanup whitespace.
- DeepConf: recomputing from stored logprobs matches the values computed online; values are ≥ log k.
- Forced answer: the probabilities over A–D sum to 1, and the top-20 contains the letters most of the time. Report
  how often a letter was missing.
- Probe: no `uid` appears in both the train and test folds; report out-of-fold metrics.
- Judges:
  - `digit_mass` distribution per monitor;
  - ratings aren't all one value;
  - the isolation assert passes.
- Output tables:
  - row counts match (runs × steps × monitors);
  - no missing `negative_type`;
  - every join key present.
- Before each commit: `git status`, with no large files.

## 10. Pending decisions
None at the moment. Record new ones here and in `notes_for_paper.md`.
