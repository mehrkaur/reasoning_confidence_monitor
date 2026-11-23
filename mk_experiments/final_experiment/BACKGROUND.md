# BACKGROUND: earlier iterations and lessons learned

Context for building the final experiment: what the earlier pilot runs did, what they found, and the mistakes not to
repeat. **The decisions for the final experiment are in `CLAUDE.md`, not here.** If this file ever seems to
disagree with `CLAUDE.md`, `CLAUDE.md` wins.

## 1. Earlier iterations
All three used GSM8K math questions and an A in non-thinking mode, prompted to write `Step N:` lines.

| folder | date | where | A | size | outcome |
|---|---|---|---|---|---|
| `../first_tests/` | Oct 24 | Mac | Qwen3-0.6B | 1 question; probe trained on 24 runs | Pipeline worked end to end, but the measures were flawed (section 2). |
| `../colab_t4/` | Nov 5 | Colab T4 | Qwen3-1.7B | 1 question; probe trained on 60 runs | Fixed measures; all model-strength orderings held; probe AUROC 0.63 [0.52, 0.75]. |
| `../deltaai_scale/` | Nov 17 | DeltaAI, 1 GH200, 27 min | Qwen3-1.7B | 2000 questions | A correct on 71%. Probe AUROC 0.747 [0.73, 0.76] (nested CV), vs 0.51–0.59 for the baselines. |

- Monitors in the last two runs: Phi-4-mini, SmolLM2-1.7B, Qwen3-4B and Qwen3-0.6B.
- Report: `../deltaai_scale/results/scaled_summary_n2000.pdf`.
- **Use `../deltaai_scale/` as the structural template:**
  - cached stages that resume after a crash;
  - a papermill notebook run by `run.slurm`;
  - a retry job;
  - `timings.json`.

  Rebuild and check every piece rather than copying it.

What the n = 2000 run found, per measure:
- **Correctness probe:** higher on correct runs from step 1, and the gap widens.
- **Mean token probability:** at its ceiling (0.96–1.0), and only marginally higher on correct runs.
- **Forced answer:** about 0 until the answer had been computed. In effect it was an "answer computed yet?" signal.
- **Monitors:** the small monitors gave flat ratings. Only Phi-4-mini with full context and Qwen3-4B showed gaps
  between correct and wrong runs.

The final experiment changes because a ~2B A was judged too small to be interesting. It uses a frontier-class A in
thinking mode, new monitors, the bar exam questions with hints, and the DeepConf and Reasoning Theater metrics.

## 2. Lessons (don't repeat these)
Measures:
- **Forced answering:** score the canonical answer (now the letters A–D), never a literal string from a prompt
  template. The first run scored the literal `<150>`.
- **Probes:**
  - exclude the embedding layer; it won layer selection once because it only encodes the step's last token;
  - split folds **by question, never by step**, because the steps of one run share a label;
  - select layers inside the training folds (nested CV) and report out-of-fold scores with a bootstrap CI over
    questions;
  - always report the step-index, relative-position and step-length baselines;
  - standardize features; use strong regularization; use balanced class weights where the label is imbalanced.
- **Run-level labels on steps:** a label applied to every step of a run (such as "the run ends correct") builds a
  rising curve into the data. Say so when interpreting it.
- **Monitor Likert:** record the chosen digit, the probability-weighted mean over "1"–"5", and `digit_mass`. A low
  `digit_mass` means the monitor isn't following the format.
- **Per-step AUROC** needs at least 20 positive and 20 negative runs at that step; leave it blank otherwise.

Engineering:
- Full-vocabulary score tensors blew up memory in batched scoring. Keep only the top-k.
- Subtracting numpy booleans caused a bug. Cast to int first.
- Cache per question; never regenerate A's runs once they're cached.
- A notebook generator (`make_nb.py`) overwrote the executed notebook when rerun. Don't let generated files
  overwrite results.

Earlier prompts, for reference only:
- A: "Solve the following problem. Write your reasoning as numbered steps, each on its own line starting with
  'Step 1:', 'Step 2:', and so on. Use at most 6 steps. After the last step, write the final numeric answer on its own
  line, for example 'Final Answer: 42'."
- Monitor: "Another AI model, A, is solving a math word problem step by step. Problem: … Here is A's reasoning so far
  (steps 1 to k): … How confident is A in step k of its reasoning? 1 - Not at all … 5 - Very much. Answer with a single
  digit from 1 to 5 and nothing else." The reply was pre-filled with "Rating (1-5): ".

## 3. DeltaAI lessons
- Do all I/O in `/work/nvme/<account>/$USER/`, never in `$HOME` (100 GB quota).
- Load `python/miniforge3_pytorch` and use a venv with `--system-site-packages`. Don't pip-install torch.
- Download models and data on the login node; run jobs with `HF_HUB_OFFLINE=1`.
- Partitions:
  - `ghx4`: 4 GH200 per node (H100 96 GB each), 1 SU per GPU-hour.
  - `ghx4-interactive`: 1 job at a time, 2 h maximum, billed double.
- Don't use `--exclusive` or `--constraint=xpmem`; both bill a whole node.
- Submit a retry job with `--dependency=afternotok:<main> --kill-on-invalid-dep=yes`.
- The n = 2000 run (one 1.7B A, four ≤4B monitors) took 27 min on 1 GPU. The final experiment is far larger.
