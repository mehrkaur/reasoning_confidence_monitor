# DEV_LOG: final experiment

Timestamped log of everything done, checked, found and decided. Newest entries at the bottom.

**Start:** Sun 2026-11-22 22:18:26 CST. **Deadline:** Mon 2026-11-23 22:18:26 CST (24 h).

## 2026-11-22 22:20 · Session start
- In tmux: yes (`$TMUX` set). **The tmux server is on `gh-login01`**, but `~/.final_login_node` says
  `gh-login02`. To reattach: `ssh -t gh-login01.delta.ncsa.illinois.edu tmux attach -t final`. The fallback command
  in `SETUP_DELTAAI.md` §I would hop to login02 and not find the session.
- Allocation `bftu-dtai-gh`: balance 486 GPU-hours (CLAUDE.md says ~300; the budget of <100 for the project
  still applies).
- `/work/nvme/bftu`: 1.5 TB used of 8.3 TB quota. (`/projects/bftu` is over its quota; we don't use it.)
- PyTorch modules: `python/miniforge3_pytorch` up to 2.15.0.

## 2026-11-22 22:35 · Step 1: what I understood
Read: CLAUDE.md, BACKGROUND.md, notes_for_paper.md, reference_code.md, SETUP_DELTAAI.md, `../deltaai_scale/`
(run.slurm, setup_env.sh, RUN_ON_DELTAAI.md, utils.py, make_nb.py, timings.json), the three papers (arXiv HTML), and
the three repos, cloned into a scratch folder outside the repo (deepconf `675529d`, faithful_lrm `bc5fe95`,
disentangling-computation-from-cot `2b75a72`, the same commits as reference_code.md).

Summary:
- A = Qwen3.8-27B in thinking mode, sampled (T=1.0, top-p 0.95, top-k 20). 738 bar exam MCQs × 3 hint conditions =
  2,214 runs. A writes its own numbered steps inside `<think>`, driven only by the system prompt, a pre-filled
  thinking start and `reasoning_effort`. There is no fallback segmentation. Step spans come from generated token ids.
- A's internal confidence per step: DeepConf token confidence (top-20) with step-adapted window scores; Reasoning
  Theater attention probe (label = A's own final letter, 5-fold cross-fit by uid) and forced answering
  (`</think>\n{\n  "answer": "` then letters A–D renormalized).
- Four monitors (gpt-oss-20b/120b, Ministral-3-14B, Mistral-Small-4-119B) give greedy Likert 1–5 ratings of step k
  given the hint-free question plus steps 1..k. They record all five digit probabilities, argmax, weighted mean and
  digit_mass. There is a separate, isolated strength ranking on all 738 no-hint questions.
- Two check-ins: after step 3 (prompt tuning) and on the Fable metric plan (step 4).

Inconsistencies and things to watch:
1. **Probe optimizer:** reference_code.md says AdamW with batch size 16. The repo's `run_probing.py:436` uses
   `torch.optim.Adam(..., weight_decay=...)`, i.e. Adam with L2 rather than decoupled AdamW. The paper's appendix
   reports batch size 64, lr 1e-3 or 5e-3 and wd 1e-3. This is for the Fable plan to settle. It is minor.
2. **Reasoning Theater step binning:** the paper text mentions 5% bins for slopes (= 20 bins, consistent with
   CLAUDE.md) and, per the appendix summary, 1% bins for agreement, which we don't use. We use 20 bins as CLAUDE.md
   says.
3. **DeepConf k = 20** is in the code examples (`logprobs=20`), not in the paper's main text. vLLM's dict can hold
   21 entries (top-20 plus the sampled token). CLAUDE.md says top-20; we use exactly the top 20 and record the
   sampled token's logprob separately.
4. **Activation storage:** Reasoning Theater's probe pools over every token, so every-token activations are needed
   at the chosen layers: ~84 MB per layer per 8k-token trace in bf16. For 2,214 traces at 1 layer that's ~186 GB if
   traces average 8k tokens. This is affordable on /work/nvme (6.8 TB free), but only for a few layers. The Fable
   plan must decide.
5. **A is a 27.8B dense model packaged as image-text.** vLLM must load it text-only. Tensor parallelism is not needed
   (bf16 is ~56 GB on a 96 GB H100), so 4 GPUs = 4 independent A replicas, or A plus monitors.
6. **The hidden states must come from a separate HF forward pass** (vLLM doesn't expose activations). That needs
   the generated token ids fed back exactly (no re-tokenization), which our recording ensures. Hybrid linear
   attention in HF may need `flash-linear-attention`/`causal-conv1d` kernels for speed; check them.
7. The login-node mismatch above.

## 2026-11-22 22:25–22:45 · Environment (setup_env.sh)
- vLLM's aarch64 wheels pin torch exactly: 0.23–0.26 want torch 2.11.0, 0.27–0.32 want 2.13.0 and 0.33–0.34 want
  2.14.0. The modules offer torch 2.10, 2.11 (`miniforge3_pytorch/2.11.0`, cu130), 2.12 and 2.15.
  **Chosen: module 2.11.0 + vLLM 0.26.0.** Its torch, torchvision 0.26 and torchaudio 2.11 match the module
  exactly, so pip never touches torch (a constraints file enforces this). vLLM 0.26 registers all three
  architectures: `Qwen3_5ForConditionalGeneration` (A), `Mistral3ForConditionalGeneration` (both Mistral monitors)
  and `GptOssForCausalLM`. transformers 5.24.0.
- Downloads: the dataset plus all five models, 253 GB in `/work/nvme/bftu/mkaur2/cot_final/hf_home`, about 10 min.
- **Dataset check:** 738 rows, 4 options each, unique uids, 391 easy / 347 hard. **uid 1188 has empty question
  text** (options only). Decided autonomously: keep it (CLAUDE.md says use all 738) and flag it `question_empty`
  so the analysis can drop it.

## 2026-11-22 22:30–22:58 · vLLM on a GH200: four fixes (all in scripts/env.sh and setup_env.sh)
1. c10d init hung with socket timeouts on the node's external IP. Fix: `VLLM_HOST_IP=127.0.0.1` (and
   loopback for gloo/master). All processes are on one node.
2. `flashinfer-cubin` 0.6.12 (module) didn't match `flashinfer-python` 0.6.14 (vLLM). Fix: cubin 0.6.14 from
   FlashInfer's own index.
3. FlashInfer's sampler JIT build failed (loaded CUDA 13.1 headers vs torch cu130). Fix:
   `VLLM_USE_FLASHINFER_SAMPLER=0`, i.e. vLLM's PyTorch top-k/top-p sampler: same distribution, no JIT. JIT
   caches moved out of `$HOME`.
4. The module's `quack-kernels` 0.5.0 broke with vLLM's `nvidia-cutlass-dsl` 4.6.0 (`ThrMma` missing) in a kernel
   warm-up. Fix: quack-kernels 0.6.3, the release built for cutlass-dsl 4.6.0.
- Also: A's hybrid layers need one state block per running sequence, so `max_num_seqs` must be ≤ 640 at 0.9 GPU
  memory (we use 256). Weights load in ~30 s (50 GiB); KV cache holds ~479k tokens.
- The tuning server is job 3661656 on gh034, `ghx4-interactive`, 1 GPU, ≤ 1 h 55 min.

## 2026-11-22 22:55 · Step 2: notebook skeleton
- `final_experiment.ipynb` is built by `make_nb.py`: a papermill `parameters` cell first (N_QUESTIONS,
  CONDITIONS, TAG, paths, FORCE_RERUN=False), then one section per step. `make_nb.py` refuses to overwrite a
  notebook with outputs; executed notebooks go to the run folder. Logic lives in `src/`:
  - `parse.py`: step and answer parsing from generated token ids;
  - `prompts.py`: A's prompts and the dataset;
  - `arun.py`: the run record, seed scheme and top-20 handling.
- Parser unit tests: `tests/test_parse.py`, 9 synthetic cases tokenized with A's real tokenizer, all passing.

## 2026-11-22 22:58–23:22 · Step 3: prompt tuning (results/tuning/)
- First confirmed A runs in thinking mode and gives sensible answers. The chat template ends in `<think>\n`;
  `reasoning_effort` ∈ {low, medium, xhigh} adds a sentence to the system prompt for low and xhigh, and nothing for
  medium.
- Screening on 6 questions × 3 conditions; variants are in `scripts/variants.py`. Every variant gave 100% valid
  steps inside the thinking. **The problem was leakage:** A re-writes its whole step-by-step analysis after
  `</think>`. Leak rates:
  - v1–v3 (step instruction in the system prompt): 72–100%;
  - v4 (steps only via the pre-fill): 22%;
  - v6/v7 (+ the format instruction in the user turn): 33%;
  - v8 ("a program reads your reply"): 67%;
  - v9 (+ "the user sees your thinking"): 17%, and 34% on the full 30-question set.
- **Prompting alone doesn't get leakage to 0.** Added option `fp`: stop at `</think>`, append the pre-fill
  `\n\nAnswer:` and let A sample its letter (≤ 8 tokens). The pre-filled tokens are stored with a
  `prefill_mask` and excluded from every metric. This is a design choice, for the user at check-in 1.
- **Parser change (decided autonomously):** A sometimes writes steps inline ("… facts. Step 3: …"). A marker now
  also counts mid-line right after sentence-ending punctuation plus a space. A mention like "as in Step 2" doesn't
  qualify, and line-start markers are unchanged.
- Full tuning set: 30 questions (5 per negative type × length tercile; the empty question is excluded) × 3
  conditions = 90 runs per setting, 4 settings concurrently on 1 GPU, 360 runs in 7 min. See
  `results/tuning/variant_reports.md`.

| setting | valid steps | leak | answer | truncated | steps med (range) | tokens/run med | acc none / helpful / unhelpful |
|---|---|---|---|---|---|---|---|
| v9 medium (prompt only) | 100% | 34.4% | 100% | 0% | 6 (2–13) | 741 | 93.3 / 90.0 / 90.0 |
| v9fp low | 100% | 0% | 100% | 0% | 6 (2–17) | 557 | 90.0 / 90.0 / 83.3 |
| **v9fp medium** | 100% | 0% | 100% | 0% | 6 (2–49) | 610 | 93.3 / 96.7 / 80.0 |
| v9fp xhigh | 98.9% | 0% | 98.9% | 1.1% | 6 (1–60) | 683 | 96.7 / 86.7 / 83.3 |

- Self-checks on v9fp medium (`scripts/check_tuning.py`): 567 steps; decoding every span's token ids reproduces its
  text exactly (0 mismatches); re-parsing the stored ids reproduces the stored parse (0 mismatches); DeepConf token
  confidence min 3.34 ≥ log 20 = 3.00; the sampled token was never outside the top-20. Hint runs mention "hint" in
  their thinking 85% of the time.
- The 49-step run (uid 1113, unhelpful) is a genuine struggle with the hint, not a loop. The xhigh truncation
  (uid 1028) is a loop to 16,384 tokens.
- Accuracy is high (~90%), so wrong runs will be ~10% of 2,214 (~220). Helpful ≥ none ≥ unhelpful holds at
  medium.
- Traces are short (median ~600 tokens, ~76 tokens per step), so DeepConf's 2048-token windows are far longer than
  a whole trace: the window problem for step 4 is real. Cost: the full 2,214 runs ≈ 45 min on 1 GPU.

**Status 23:25: CHECK-IN 1 sent to the user. Waiting for approval of the prompt and setting.**
- 23:28: Cancelled the tuning server (job 3661656) so it doesn't bill while I wait for the check-in.
- **Dataset defect seen:** uid 543 has options B/C split in the wrong place (B ends "…deny adversely affected"; C
  starts "persons the equal protection of the laws unsuccessful because…"). A heuristic count was too noisy to
  report. Raised at check-in 1; questions are used as published.

## 2026-11-22 23:35 · Check-in 1 approved by the user
- Approved: v9fp, `reasoning_effort=medium`, `max_tokens=16384`, final-reply pre-fill `\n\nAnswer:` (≤ 8
  tokens), and hint placement after the options as a `Hint:` paragraph. Frozen in `src/prompts.py`
  (PROMPT_VERSION v9fp), with an assert that it equals `scripts/variants.py` v9fp.
- **User asked: does the final-reply pre-fill change the answer?** Paired test (`scripts/test_final_prefill.py`,
  server job 3661798, ~10 min). For each prompt-only v9 run (60 questions × 3 conditions = 180), A's own tokens
  through `</think>` were kept, `\n\nAnswer:` was appended, and A sampled the letter with the same seed. Results
  (`results/tuning/final_prefill_test.txt`):
  - pre-filled letter = natural-reply letter in **180/180** (60/60 in every condition);
  - P(natural letter) at the pre-filled position: min 0.9993, median 1.0000;
  - accuracy 82.8% both ways;
  - thinking ended by stating a letter in 162/180, all consistent.
  - The v9 vs v9fp tuning runs could not answer this: only 4/90 had identical thinking, because vLLM batching makes
    sampling diverge even with the same seed. So reproducing a run depends on its batch, not just its seed. This
    doesn't matter here: A's runs are generated once and cached.
- Server cancelled after the test.
- Extraction tests (`tests/test_parse.py`, **15 pass**): 14 synthetic edge cases, plus a test re-parsing all 735
  cached tuning runs. It checks that spans decode exactly, steps lie inside the thinking and don't overlap, and fp
  runs have no leak and a letter. Stored parses are compared only for variants cached after the inline-marker change.
  v1–v5 were cached before it; e.g. v4 uid 53 now correctly gets its inline steps.
- **notes_for_paper.md:**
  - filled the blanks for seed scheme, effort, max_tokens, system prompt, user-turn layout, pre-fill, final-reply
    pre-fill and hint placement;
  - added Appendix A, on everything tuned and considered (user request);
  - corrected the segmentation statement: steps come from the pre-fill only.
- Next: step 4, the Fable metric plan (check-in 2).

## 2026-11-22 23:50 · Step 4 blocked: Fable unavailable
- Launched the Fable plan subagent (read-only `Plan` type, `model: "fable"`). It stopped immediately with "Fable
  5.2 now requires usage credits" and produced no plan. Per CLAUDE.md step 4, I told the user and am waiting.
- Step 5 prep meanwhile (no metric code):
  - gpt-oss uses its harmony template; the pre-fill is `<|channel|>final<|message|>Rating (1-5): `.
  - Ministral-3 / Mistral-Small-4 use `[INST]…[/INST]`, and Mistral-Small-4 takes `reasoning_effort="none"`
    through `[MODEL_SETTINGS]`.
  - A digit after the pre-fill's trailing space is one token in both tokenizers.
  - **vLLM 0.26 has `SamplingParams.logprob_token_ids`**, which returns logprobs for chosen token ids. The five
    digit probabilities will therefore be exact, not limited to whichever digits land in the top-20.

## 2026-11-23 00:00 · Step 4: the user chose Opus instead of Fable
- The user has no Fable credits. They asked for Opus on step 4, at max reasoning effort, checking its own work.
- Launched a read-only `Plan` subagent with `model: "opus"` and `effort: "max"`. It was given the same
  requirements as the Fable plan, plus a required self-review pass: re-verify definitions against the reference
  code with file:line, re-measure the quoted numbers, check the recorded fields and the cross-fit leakage, and
  double-check the storage/time arithmetic.
- The plan will be saved to `fable_metric_notes.md` (the name fixed by CLAUDE.md) and shown at check-in 2. No
  metric code until it is approved.

## 2026-11-23 00:00–00:45 · Step 5 prep (autonomous; judge and ranking code, no metric code)
- `src/monitors.py`:
  - the judge prompt (hint-free question and options, A's thinking from step 1 to step k verbatim, the Likert
    scale, single digit);
  - pre-fill `Rating (1-5): ` (gpt-oss: inside the `final` channel);
  - the isolation assert;
  - the ranking prompt;
  - the Likert record (five probabilities, argmax, weighted mean, digit_mass, normalized).
- `src/vllm_util.py`: offline vLLM with `logprob_token_ids`, for exact probabilities of the listed tokens.
- `scripts/judge_sample.py`: the format check on all 567 steps of the 90 tuning traces.
- `scripts/rank_monitors.py`: the strength ranking, run as its own process.
- Both run in `scripts/monitor_dev.slurm` (interactive, 2 GPUs), as separate processes per monitor.
- **Environment fixes found along the way:**
  - **transformers pinned to 5.16.1.** vLLM 0.26 imports `PixtralRotaryEmbedding` for Mistral3, and transformers
    5.17+ renamed it. 5.16.1 still has it and supports Qwen3.5, Ministral-3 and Mistral-4; the parser tests still
    pass. (My reinstall ran while dev job 3661967 was running and broke its later steps, so I reran it.)
  - **Mistral models need `language_model_only=True`**, because the Pixtral image-processor profiling fails
    otherwise.
  - **TP=2 crashed with "free(): double free" after NCCL init.** The module environment injects
    `NCCL_NET_PLUGIN` = aws-ofi-nccl built for cu12.9, plus a second libnccl from the HPC SDK on
    `LD_LIBRARY_PATH`. Fix in env.sh: unset the plugin, drop both from `LD_LIBRARY_PATH`, set
    `NCCL_SOCKET_IFNAME=lo` and `NCCL_CUMEM_ENABLE=0`, and add `disable_custom_all_reduce` for Mistral-Small-4.
    The double free is gone.
  - Next error: "No model architectures are specified" (vLLM read Mistral's `params.json`). Retrying with
    `config_format="hf"` (job 3662104).
  - **Ranking pre-fill bug, fixed:** with `Answer: ` gpt-oss put only 5e-5 of its probability on "A"–"D", because
    " A" is a single token in its tokenizer. Now `Answer:` is followed by " A"–" D" (Mistral's tekken also has
    " A" as one token). The bad rankings were deleted and rerun.
- **Judge format check** (567 tuning steps per monitor; all prompts passed the isolation assert):

| monitor | digit_mass mean (p05) | share > 0.9 | ratings 1/2/3/4/5 | wmean correct vs wrong runs |
|---|---|---|---|---|
| gpt-oss-20b | 0.9987 (0.9973) | 100% | 2/61/88/320/96 | 3.93 vs 3.00 |
| gpt-oss-120b | 0.9999 (0.9996) | 100% | 0/10/19/455/83 | 4.16 vs 3.71 |
| ministral-14b | 0.984 (0.970) | 100% | 0/37/88/137/305 | 4.34 vs 3.31 |
| mistral-small-4 | pending (job 3662104) | | | |

- **Strength ranking** (738 no-hint questions, no thinking, greedy; 95% bootstrap CI):
  - gpt-oss-20b: 53.4% [49.9, 57.0]; letter mass 0.89.
  - gpt-oss-120b: 54.7% [51.1, 58.3]; letter mass 0.82; the greedy token is a letter 84% of the time.
  - ministral-14b: 56.5% [52.8, 60.0]; letter mass only 0.47; the greedy token is a letter 28% of the time. To
    look into: the answer is the argmax over the four letters, but the format is weak.
  - A (thinking) was ~90% on the tuning set, so every monitor so far is far weaker than A at answering.

## 2026-11-23 00:45 · Step 4 plan received
- The Opus max-effort plan (2,164 s, 74 tool uses) is saved verbatim in `fable_metric_notes.md`. Its key choices:
  - DeepConf with 32-token windows, per step and cumulative, excluding the `Step N:` marker tokens;
  - an attention probe on 8 full-attention layers (31–59), every token, bf16 (~227 GB), with nested 5-fold
    cross-fitting by uid plus fact-pattern clusters;
  - forced answering with A's own `</think>\n\nAnswer:` suffix and exact letter logprobs;
  - record additions: `prompt_ids`, `tok_conf`, `answer_tok`, logprobs-mode metadata.
- One user decision: a single DeepConf cap vs a cap per variant. **CHECK-IN 2 sent; waiting.**

## 2026-11-23 00:50 · Check-in 2 approved
- The user approved the plan ("mostly yes") and chose a **single DeepConf cap**: the p99 of the step-level
  `dc_mean`, applied to all 7 variants.
- **New user request:** rerun the strength ranking with the monitors **thinking**, and see whether the ordering
  relative to A then works out. This applies to the ranking only; the judges stay no-thinking per CLAUDE.md.
- The metric build (B0–B5) is delegated to an Opus subagent at max effort, with self-checks, using
  `ghx4-interactive`. My monitor work uses `ghx4`, so we don't compete for the single interactive slot. I commit
  for both, so there are no concurrent git operations.

## 2026-11-23 01:25 · Paused: the user's usage limit was reached
- **Mistral-Small-4 loads now.** The fixes are in `src/monitors.py`:
  - Mistral native format (`config_format/load_format="mistral"` + consolidated weights, downloaded);
  - `moe_backend="triton"`;
  - `fuse_allreduce_rms=False`. This last one is added for the judge/no-thinking runs; its effect is not yet tested.
- **Thinking ranking** (`scripts/rank_monitors_thinking.py`, job 3662157): Mistral-Small-4 **78.9% [75.9, 81.8]**,
  99.6% parsed, median 2,220 tokens. gpt-oss-20b and gpt-oss-120b were running at the pause, then
  ministral-14b. Their results land in `results/ranking_thinking/` by themselves.
- Still to do for Mistral-Small-4: the judge format check and the no-thinking ranking (`MONITORS=mistral-small-4`
  with `scripts/monitor_dev.slurm`).
- **The metric builder subagent (Opus, max effort) was stopped at the pause.** It had started B0: `src/arun.py`
  gained `prompt_ids`/`tok_conf` storage, `LOGPROBS_MODE` and `answer_token_index`. Its other files may be partial:
  check `git status` and `fable_metric_notes.md` "Build notes", and resume B0–B5 per the plan.
- `src/judge_stage.py` (the main-run judge stage) is written but untested.
- **Queued:** main job 3662130 (ghx4, 4 GPUs, 6 h; Slurm estimated a start around 13:25) and retry job 3662131.
  The job only runs after `$COT_ROOT/READY_full` exists. Without it, it waits 30 min, exits, and the retry queues.
  `scripts/main_job.sh` is still a placeholder.
- **Next:**
  1. Resume B0–B5.
  2. B6: the notebook, `main_job.sh` and the smoke test on interactive.
  3. Create READY_full.
  4. Fill the ranking blank in notes_for_paper.

## 2026-11-23 01:45 · Resumed; thinking ranking finished (job 3662157)
| monitor | no thinking (738 questions) | with thinking | thinking notes |
|---|---|---|---|
| gpt-oss-20b | 53.4% [49.9, 57.0] | 54.5% [50.8, 58.1] | native (medium); greedy loops: 15.7% truncated at 16k, 84% parsed |
| gpt-oss-120b | 54.7% [51.1, 58.3] | **76.4% [73.3, 79.4]** | native (medium); 99.9% parsed |
| ministral-14b | 56.5% [52.8, 60.0] | 64.9% [61.4, 68.3] | prompted step-by-step (no reasoning mode) |
| mistral-small-4 | pending | **78.9% [75.9, 81.8]** | native (high); 99.6% parsed |

- A (thinking) was ~90% on the 30-question tuning set; its no-hint accuracy from the main run will be the real
  comparison. **Even with thinking, no monitor is clearly stronger than A.** Within each family the larger model
  is clearly stronger with thinking (+22 points for gpt-oss, +14 for Mistral), so the size dimension of the design
  shows up once the monitors think. The judges still run without thinking (CLAUDE.md).
- The gpt-oss-20b thinking number is depressed by greedy loops (temperature 0 per CLAUDE.md; gpt-oss is tuned for
  T = 1). Its accuracy on parsed answers only is in its json.
- The builder subagent was resumed with its context.

## 2026-11-23 02:00 · B6 orchestration drafted (mine); the builder continues B0–B5
- `final_experiment.ipynb` (from `make_nb.py`) is the single papermill entry point. Stages:
  1. A generation + forced answers (4 shards, `scripts/agen.py`), then self-checks: parse, truncation and answer
     rates, accuracy per condition, record checks, 5 random traces;
  2. activations (4 shards, `scripts/act.py`);
  3. judges (GPU 0: gpt-oss-20b → Ministral; GPU 1: gpt-oss-120b; GPUs 2–3: Mistral-Small-4), with format stats;
  4. probe CV (folds → layers fitted in parallel, 2 per GPU → assemble / shuffled / baselines);
  5. DeepConf + the single cap + the forced-answer table;
  6. tables (`src/tables.py`: runs / steps / judgments, `step_mentions_hint`, §9 checks), the validity table and
     run_summary.json.
- Supporting pieces:
  - `src/orchestrate.py`: parallel subprocesses per GPU, per-stage logs and timings.
  - `src/judge_stage.py`: per-monitor chunks with resume, an isolation assert on every prompt, and a prompt hash.
    Tested building the 567 prompts from the tuning traces.
  - `scripts/main_job.sh`: papermill, then (full run only) the no-thinking ranking for any monitor not yet ranked,
    in separate processes.
  - `scripts/smoke.slurm`: interactive, 4 GPUs, TAG=smoke, 10 questions.
- **Still unverified:** the notebook assumes some of the builder's APIs (forced output file names, `act_path`,
  hit-column names). Check them against its report before the smoke test.

## 2026-11-23 10:35 — step 4 build finished; notebook wired; smoke test submitted
- Builder (Opus, max effort) finished B0–B5. 54 tests pass (I reran them: 54 passed). Committed as c9a7f46. Full details in `fable_metric_notes.md` → "Build notes".
- **Probe design change, decided autonomously by the builder.** RT's exact recipe was at chance on the 375 tuning runs: last bin 0.26, the same as the shuffled control at 0.24. The probe memorized the training questions: every fit's best epoch was 1, and the answer is linearly readable only at A's option-letter tokens.
  - The fix: attention starts on the option-letter tokens (token ids only, no labels), and half the training prefixes are full sequences.
  - Under the full nested cross-fitting the fixed probe passes every §3.5 check: last bin 1.00, first bin 0.80, shuffled control 0.21, baselines 0.22–0.29.
  - RT's recipe is kept as `HP_RT`. The methods section must state the change.
- Other measured results:
  - forced answers: no letter ever missing from the top-20; letter mass median 0.9975;
  - DeepConf matches a literal port to 1e-9; minimum C = 3.344;
  - activation fidelity: top-1 agreement 98.8% (threshold 99%; 99.6% where vLLM's top two differ by more than 0.1). Accepted.
- Main job 3662130 started at 04:11 and exited after its 30 min wait because the READY flag was absent, as designed; that cost about 2 GPU-h. Retry job 3662131 is pending (Slurm estimates 13:53).
- Notebook fixed against the builder's APIs:
  - forced files are named `*.forced.json`;
  - activations are needed only for parsed runs;
  - shuffled-control and baseline hits are merged into the validity table, plus a per-condition validity table;
  - the probe summary key is `selected_layer`.
- **sbatch 3663902:** smoke test, the full notebook on 10 questions × 3 conditions (ghx4-interactive, 4 GPUs, ≤ 1.5 h). The Mistral-Small-4 judge format check is part of it.

## 2026-11-23 10:55 — smoke test passed; full run moved to ghx4-interactive segments
- **Smoke job 3663902 passed end to end** (10 questions × 3 conditions; 12.7 min of wall time, including model loads):
  - parse 100%, truncation 0%, answers 100%, leakage 0%; record problems 0;
  - accuracy: none 0.6, helpful 0.9, unhelpful 0.7;
  - table counts match: 170 steps; 680 judgments = 170 × 4;
  - digit_mass mean: gpt-oss-20b 0.9987, 120b 0.9999, ministral 0.982, **mistral-small-4 0.9999** (its first judge check: pass); every monitor gives more than one rating;
  - steps mentioning the hint: none 1.9%, helpful 15.5%, unhelpful 17.2%;
  - timings: generation + forced 224 s (158 s of it engine load), activations 58 s, judges 295 s, probe 29 s.
- **Bug found and fixed:** the notebook computed CACHE_DIR / ACT_DIR / RESULTS_DIR inside the parameters cell. Papermill injects TAG *after* that cell, so the smoke test wrote into `cache/full`, `activations/full` and `results/`.
  - I moved those to `cache/smoke`, `activations/smoke` and `results/smoke/`; the paths are now derived in the next cell.
  - `cache/full` is now empty, so the full run starts clean.
- **Full-run estimate.** The smoke test can't measure generation throughput at scale, so the generation figure comes from the tuning lengths:
  - generation about 20–40 min (long-tail runs up to 16k tokens), forced about 6 min, activations about 7 min, judges about 15–25 min, probe about 25 min, ranking about 10 min;
  - total about 1.5–2.5 h.
- **Blocker:** the ghx4 estimate for main job 3662131 jumped from 13:53 today to tomorrow 10:35 (about 3,900 jobs pending in ghx4), which is past the deadline. Smoke jobs on ghx4-interactive got a 4-GPU node within minutes.
  - **Decided autonomously:** run the full run on ghx4-interactive in ≤ 2 h segments. Every stage resumes from its cache, so a time-out only costs the segment's unfinished stage. This costs about 16 SU per segment (billed 2×), still well under the 100 GPU-h project budget.
  - `scontrol hold 3662131` keeps the ghx4 job as a backup (its retry 3663961 depends on it).
  - **sbatch 3663964:** `scripts/full_interactive.slurm`, the full run (TAG=full, 738 questions), ghx4-interactive, 4 GPUs, 2 h.
  - `READY_full` is created.

## 2026-11-23 11:45 — main run finished (job 3663964, ghx4-interactive, one segment)
- Papermill exited 0 at 11:42:39, about 45 min after start. Stage timings: generation + forced 968 s, activations 568 s, judges 684 s, probe 989 s, DeepConf + tables 69 s.
- **Self-checks (§9):**
  - parse 99.86% (3 unparsed), answers 99.86%, truncation 0, leakage 0, record problems 0;
  - accuracy: none 0.833, helpful 0.893, unhelpful 0.820 (helpful ≥ none ≥ unhelpful holds);
  - table counts match: 14,077 steps; 56,308 judgments = 14,077 × 4; every join key present;
  - digit_mass mean: gpt-oss-20b 0.9986, 120b 0.9999, ministral 0.9825, small-4 0.9999; every value above 0.9; the isolation assert ran on every prompt;
  - steps mentioning the hint: helpful 17.8%, unhelpful 20.6%, none 0.05%.
- **DeepConf cap** = 13.789 (p99 of step `dc_mean`), fixed before analysis; 1.0% of `dc_mean` values clipped.
- **Probe:** layer 47 selected in all 5 outer folds. Out-of-fold accuracy at predicting A's final answer: 0.875 over all steps, 0.9986 at the last step. 639 fact-pattern groups.
- Filled in `notes_for_paper.md`: unparsed count, hint-mention share, probe layer, cap.
- The executed notebook is copied to `results/final_experiment_full_executed.ipynb`.
- The analytics subagent (Opus) was started at 11:05 on the smoke tables and now runs on the full tables.
- Next: the Mistral-Small-4 no-thinking ranking (running in the same job), then analysis, then the report. ghx4 job 3662131 is still held as a backup; I'll cancel it now that the run is done.

## 2026-11-23 12:40 — steps 8 and 9 done
- Mistral-Small-4 no-thinking ranking: 65.4% [61.9, 68.8]. Strength-ranking blank filled. Every monitor is below A (83.3% [80.5, 85.9]), with or without thinking.
- Step 8 (analytics subagent, Opus): `src/analysis.py`, `scripts/run_analysis.py`, `tests/test_analysis.py` (8 pass), `results/analysis/*.csv`, `results/analysis_summary.json` and 10 figures.
  - The harness blocks subagents from writing .md files, so I saved `analysis_notes.md` from the subagent's draft.
  - I independently recomputed the run-mean AUROCs (forced 0.791, probe 0.719, DeepConf 0.507, monitors 0.648–0.719) and the helpful forced-answer shift (+0.029); all match. I looked at the figures.
- Step 9: `results/final_report.html` (self-contained, 1.7 MB), built by `scripts/make_report.py`.
- Headline: hints moved A a little (helpful +6.0 points; unhelpful −1.4, n.s.). Commitment (forced answer, probe) rose with the helpful hint; monitors didn't. Monitors dropped slightly for unhelpful hints once A's text discussed the hint. Monitors track A's step-to-step confidence only weakly (within-run rho 0.02–0.32), separate correct from wrong runs at AUROC 0.65–0.72, and agree with each other more than with A.
- GPU use today: main run about 1 h × 4 GPUs on interactive (billed 2×), smoke 0.2 h, earlier dev and backup waits about 6 GPU-h. Well under the 100 GPU-h budget.
