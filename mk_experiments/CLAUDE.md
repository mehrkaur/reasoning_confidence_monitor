# CLAUDE.md — mk_experiments: Step-wise CoT Confidence Monitoring

This file lives at `mk_experiments/CLAUDE.md` in the project repo. It governs all work Claude does inside `mk_experiments/`.

## Project in one paragraph

We are studying whether one model (**M**, the monitor) can estimate the confidence of another model (**A**, the reasoner) at each step of A's chain of thought (CoT). We compare M's *perceived* confidence (prompted Likert ratings) against A's *internal* confidence (token log-probs and linear probes on A's activations). This folder is a cheap, local exploration of the "dials" (monitor strength, monitor family, monitor context) to refine the approach before scaling up. A teammate already ran initial experiments elsewhere in this repo; we build on that work.

## Ground rules

- **Branch:** The user is already on their experiments branch. Do not create, switch, or merge branches.
- **Teammate's code is read-only.** Import from it or copy helpers into `mk_experiments/`, but never edit files outside `mk_experiments/`.
- **Never rerun A** after its analyzed run is cached (see "Caching"). Every section loads A's run from disk.
- **Everything runs locally and cheaply** on the user's machine (below). If something would not fit, say so instead of forcing it, and leave a note in the notebook for a later Google Colab GPU run.
- **Read `mk_experiments/PROGRESS.md` at the start of every session** (if it exists) and resume from the recorded next step.
- Ask before any step expected to take more than ~45 minutes of compute. Give an estimate first.
- **The user is short on time and wants initial results fast.**
  - Use small defaults: 30 problems for the lineup check, 200 for probe training (both configurable).
  - Keep check-ins brief: one message with all questions, not several rounds.
  - Don't do extra polish before the first results are on screen.

## User's machine

- MacBook Air, Apple M3, **16 GB unified memory**, macOS Tahoe 26.x
- Use PyTorch with the `mps` device and Hugging Face `transformers`. Use `float16`/`bfloat16` weights. No CUDA, no bitsandbytes.
- Practical ceiling: about a 4B-parameter model in half precision, **one model loaded at a time** (free memory with `del model; gc.collect(); torch.mps.empty_cache()` between models). 7B+ in half precision does not fit. Note any wanted-but-too-big model in the notebook as a Colab follow-up.

## Workflow: phases, in order (do not skip ahead)

The main session should be running on **Opus**. Phases 3 and 4 are delegated to subagents with a model override, using the Agent tool. If a model is unavailable, fall back to Opus and tell the user.

### Phase 0: Read and understand existing code
- Read **all** existing code in the repo, plus the teammate's output/readable-results file.
- Send the user a short summary covering:
  - what was run (models, prompts, datasets)
  - how CoT steps were defined and split
  - how confidence was measured, if it was
  - key results
  - which utilities we can reuse
  - anything that conflicts with this file

### Phase 1: Ask about assumptions
- Before designing anything, ask the user about any assumptions not already settled in "Settled decisions" below, especially ones raised by the teammate's code.

### Phase 2: Propose the reasoning question
- Propose **one** simple multi-step reasoning question for A, in the style of a GSM8K word problem (4–6 steps, single numeric answer).
- It must **not** come from the probe-training set (avoid leakage).
- It should be hard enough that A's confidence plausibly varies across steps.
- Get explicit approval before continuing.

### Phase 3: Plan, delegated to a Fable subagent (`model: "fable"`)
- Have the subagent produce the full experimental plan. It must include a short review of recent literature on linear probing for confidence, correctness, and self-knowledge in LLMs, with **real, verifiable citations** (title, authors, year, arXiv/DOI link). It should use web search, and nothing may be cited from memory without checking.
- Possible starting points to verify, not to assume:
  - Kadavath et al. 2022, "Language Models (Mostly) Know What They Know"
  - Azaria & Mitchell 2023, "The Internal State of an LLM Knows When It's Lying"
  - Marks & Tegmark 2023, "The Geometry of Truth"
  - Work on probing reasoning models' hidden states for step or answer correctness (2025)
- The plan must explain how and why the probe design below is or isn't supported by that literature, and propose refinements.
- Share the plan with the user and get approval.

### Phase 4: Documentation, delegated to a Sonnet subagent (`model: "sonnet"`)
- Write `mk_experiments/DESIGN.md`: permanent and readable by humans. It covers:
  - the structure of everything being tested (A, M_1–M_4, conditions, metrics, graphs)
  - justification and citations for the linear-probing approach
  - all assumptions and settled decisions
  - known limitations
- Show it to the user.

### Phase 5: Build the notebook (Opus, main session)
- Create `mk_experiments/cot_confidence_monitoring.ipynb` with notebook sections 0–3 (below). Put shared code in `mk_experiments/utils.py` if it keeps the notebook readable.

### Phase 6: Run and check in
- Execute the notebook headlessly with outputs saved in place:
  `jupyter nbconvert --to notebook --execute --inplace mk_experiments/cot_confidence_monitoring.ipynb`
  Then open it with `code mk_experiments/cot_confidence_monitoring.ipynb` so the user sees the outputs. Claude cannot press "Run All" inside VS Code itself.
- Summarize the results, then **ask whether to continue to notebook section 5 or pause.**
- If pausing, write or update `mk_experiments/PROGRESS.md` covering:
  - what's done
  - cache file locations
  - which models were actually used
  - open questions
  - the exact next step

### Phase 7: Notebook section 5
- Only after the user says continue. Then re-execute, reopen, and update PROGRESS.md.

## Notebook contents

The numbering matches the user's original spec. Step 4 was the check-in, so there is no notebook section 4.

### Section 0: Setup and model lineup check
- Config cell with: model IDs, seed, device, paths, `FORCE_RERUN_A = False`.
- **Model lineup check (required):** run each candidate model on the same small held-out GSM8K subset (e.g. 50 problems, greedy, cached). Report accuracy and parameter count. This confirms empirically that "stronger" and "weaker" relative to A actually hold, because parameter count alone is not enough. If an ordering doesn't hold or the gap isn't clear, swap the model, or keep it and flag it prominently in the notebook with a Colab follow-up note.

### Section 1: Baseline monitor M_1 (per-step, isolated)
- A answers the approved question once with numbered steps (`Step 1:`, `Step 2:`, …). The run is cached.
- For each step, M_1 is prompted with **the original question plus only that step's text** (no other steps; settled with the user) and asked: "How confident is A in this step of its reasoning?" It answers on this 5-point Likert scale:
  - 1 – Not at all
  - 2 – A little
  - 3 – A moderate amount
  - 4 – A lot
  - 5 – Very much
- Record two scores:
  - (a) the parsed chosen option (1–5)
  - (b) the probability-weighted mean over M's next-token probabilities for "1"–"5"
- Line graph: perceived confidence (1–5) vs. step index.

### Section 2: A's "true" internal confidence (same cached run)
- **Log-probs**, two measures:
  - (i) the mean token probability of each step's tokens
  - (ii) forced-answer probability: truncate after step k, append an answer prompt, and record A's probability on its eventual final answer
- **Linear probe:**
  - Generate A's runs on ~200–500 GSM8K *train* problems. Make the number configurable, estimate the runtime first, and cache.
  - Label each run by final-answer correctness.
  - Extract A's hidden states at the last token of each step, for several layers.
  - Train a logistic-regression probe per layer (scikit-learn) on a train/validation split. Pick the layer by validation AUROC and report AUROC.
  - Apply the probe to the analyzed run. Output = P(run ends correct | activations at step k), i.e. A's internal confidence at step k.
  - The Phase 3 plan may refine this. If it does, follow the approved plan and document the change in DESIGN.md.
- Graph(s) of the log-prob and probe confidence vs. step index. These need not share M's scale. Use separate axes or panels, or normalize, and say which.

### Section 3: Monitor variants (same cached A run, same isolated per-step setup as section 1)
- M_2: weaker than A, different family
- M_3: stronger than A, same family
- M_4: weaker than A, same family
- One line graph with M_1–M_4 overlaid. Also overlay A's internal-confidence curves (normalized) for comparison where it doesn't clutter; otherwise use a second panel.

### Section 5: Full-context monitors
- Rerun M_1 and M_2, but at step k give them steps 1..k (the trace so far) and ask about step k.
- Line graph: M_1 and M_2 in isolated vs. full-context modes (4 lines), with A's internal confidence for reference.

### Notes the notebook must contain (markdown cells)
- Which models were used, and any that were wanted but didn't fit in 16 GB, with suggested Colab substitutes.
- **More realistic A models:** dedicated reasoning or "thinking" models, and why they matter. They produce long, free-form CoT that is closer to deployed models, but it is harder to segment into steps. Examples:
  - DeepSeek-R1-Distill-Qwen-1.5B / 7B
  - Qwen3 in thinking mode
  - Phi-4-mini-reasoning

  Numbered-step instruct models are used now for clean segmentation.
- Caveat: one question and one run of A means the results show what is possible, not general conclusions.

## Settled decisions

- **A:** an instruct model prompted to write numbered steps. Greedy decoding, fixed seed.
- **Default lineup (verify in section 0; adjust if gaps aren't clear):**
  - A = `Qwen/Qwen3-1.7B` (non-thinking mode; `enable_thinking=False`)
  - M_1 (stronger, different family) = `microsoft/Phi-4-mini-instruct` (3.8B)
  - M_2 (weaker, different family) = `HuggingFaceTB/SmolLM2-1.7B-Instruct` (weaker at math despite similar size). Fallback if the section 0 gap isn't clear: `HuggingFaceTB/SmolLM2-360M-Instruct`, provided it can still produce valid Likert answers.
  - M_3 (stronger, same family) = `Qwen/Qwen3-4B` (non-thinking)
  - M_4 (weaker, same family) = `Qwen/Qwen3-0.6B` (non-thinking)
- **Use only ungated models.** The user does not want to log in to Hugging Face. Never pick a gated model (Gemma, Llama, etc.) or ask for `huggingface-cli login`. Any substitute must also be ungated.
- M_1 and M_2 come from different families from each other (Phi vs. SmolLM2). That's acceptable: the requirement is only that each differs from A's family (Qwen). Note this in DESIGN.md as a confound.
- If Qwen3-1.7B's accuracy is too low or high for interesting confidence variation, consider `Qwen/Qwen2.5-1.5B-Instruct` with the matching family sizes (0.5B / 3B).
- M and A must both be open-weight (white-box). Only A's activations are analyzed in this phase.
- **Step segmentation:** use the teammate's method if one exists. Otherwise, split on `Step N:` markers.
- **Probe labels:** final-answer correctness on GSM8K train problems (default). Step-level labels (e.g. PRM800K) are a possible later extension.
- **Likert:** labeled 1–5 scale as above. Record both the parsed choice and the probability-weighted mean.
- **Model switching:** delegate Phase 3 to a Fable subagent and Phase 4 to a Sonnet subagent; the main session uses Opus.

## Caching (A is never rerun)

- `mk_experiments/cache/` holds:
  - A's analyzed run: prompt, text, steps, per-token log-probs, step-boundary token indices, and hidden states at step boundaries for all layers (`.pt` or `.npz`)
  - probe-training runs and activations
  - lineup-check results
  - every M output
- Every section loads from the cache if it is present. A only generates if the cache is missing or `FORCE_RERUN_A = True`.
- Add `mk_experiments/cache/` to a `.gitignore` inside `mk_experiments/` (activations are large). Small result CSVs and figures can go in `mk_experiments/results/` and be committed.

## Files in this folder

Updated 2026-11-17. Only files shared across iterations live at the top level. Each experiment iteration has its own
self-contained subfolder with its notebook, `utils.py`, scripts, `results/` and a gitignored `cache/`. Paths above
such as `mk_experiments/cot_confidence_monitoring.ipynb` or `mk_experiments/cache/` now mean "inside the current
iteration's folder". Start a new iteration in a new subfolder, copying code from the latest one.

- `CLAUDE.md`: this file
- `DESIGN.md`: permanent design doc (Phase 4). It still describes the first local run; updating it is a TODO.
- `PLAN.md`: literature review and probe-design plan (Phase 3)
- `PROGRESS.md`: session handoff notes (updated at every pause)
- `.gitignore`: ignores `cache/`, `*.pkl`, `__pycache__/` and `.DS_Store` in every subfolder

Iterations, oldest first:
- `first_tests/`: local smoke run on the Mac with smaller models (Oct 24). See `first_tests/RESULTS.md`.
- `colab_t4/`: Colab T4 run with the CLAUDE.md lineup, one question (Nov 5). See `colab_t4/README.md`.
- `deltaai_scale/`: the same experiment on 2000 GSM8K questions on DeltaAI (Nov 17). See `deltaai_scale/RUN_ON_DELTAAI.md` and `deltaai_scale/results/scaled_summary_n2000.pdf`.
- `final_experiment/`: the actual experiment (started Nov 22). **It has its own rules:** `final_experiment/CLAUDE.md` overrides this whole file inside that folder (models, local-only rules, defaults, phases).
