# Analysis notes (step 8)

*Analytics subagent (Opus), 2026-11-23; saved by the coordinator, who spot-checked the headline AUROCs and shifts
independently.*
- Code: `src/analysis.py`, `scripts/run_analysis.py`, `tests/test_analysis.py` (8 tests pass).
- Numbers: `results/analysis_summary.json`. Long tables: `results/analysis/*.csv`. Figures: `results/figures/`.
- Rerun (about 2.5 min, CPU):
  `python scripts/run_analysis.py --results-dir results --fig-dir results/figures --out-json results/analysis_summary.json`

## Headline findings
All CIs are 95% bootstraps over questions. Scores are normalized to [0, 1]. Forced answer and probe measure
commitment to A's eventual answer, not correctness.

1. **Hints moved A little.**
   - Accuracy: none 0.833 [0.806, 0.859], helpful 0.893 [0.870, 0.915], unhelpful 0.820 [0.794, 0.847].
   - Paired shifts: helpful +0.060 [0.031, 0.089]; unhelpful −0.014 [−0.042, 0.015].
   - Easy vs hard unhelpful hints: no difference (−0.002 [−0.058, 0.054]).
   - Only the helpful hint gives a reliable expected direction.
2. **The internal measures split.**
   - Commitment (forced answer, probe) rises with the helpful hint: run-mean shift +0.029 [0.018, 0.041] and
     +0.032 [0.019, 0.044].
   - It also rises slightly with unhelpful hints:
     - probe +0.023 [0.009, 0.037];
     - forced answer +0.020 [0.005, 0.035] for easy hints and −0.004 for hard ones (hard − easy −0.023 [−0.045, −0.003]).
   - DeepConf doesn't move with the helpful hint (−0.003 [−0.011, 0.005]). It falls with the unhelpful one:
     step mean −0.014 [−0.022, −0.006], cumulative −0.016 [−0.023, −0.009]. No easy/hard difference.
3. **Monitors miss the helpful-hint rise in commitment.** Their helpful shifts run from −0.007 to +0.001, all CIs near 0.
   - Unhelpful hints lower ratings slightly: gpt-oss-20b −0.015 [−0.022, −0.009], gpt-oss-120b −0.007
     [−0.011, −0.003], Mistral-Small-4 −0.013 [−0.018, −0.007], Ministral −0.002 [−0.008, 0.004].
   - Hard hints lower ratings more than easy ones for Mistral-Small-4 (−0.015 [−0.026, −0.004]) and Ministral
     (−0.018 [−0.030, −0.005]).
   - Within position bins of unhelpful runs, monitors rate steps lower once A's visible text has mentioned the hint:
     Mistral-Small-4 −0.025 [−0.042, −0.008], gpt-oss-120b −0.015 [−0.026, −0.004], the other two about −0.012
     (CIs include 0).
   - The internal measures show no such difference (all CIs include 0).
   - So the monitors' hint response seems to come from A's written discussion of the hint, not from A's internal
     state.
4. **Correct vs wrong runs (run-mean AUROC).**
   - Internal measures: forced answer 0.791 [0.758, 0.822]; probe 0.719 [0.679, 0.760]; DeepConf step mean 0.507
     [0.470, 0.546], at chance (the other DeepConf variants 0.48–0.57).
   - Monitors: gpt-oss-20b 0.647 [0.610, 0.684], Ministral 0.700 [0.664, 0.733], gpt-oss-120b 0.693
     [0.661, 0.725], Mistral-Small-4 0.719 [0.683, 0.752].
   - At the first step: forced answer 0.785, with its probability on the correct option at 0.891 [0.871, 0.909];
     monitors 0.52–0.53.
   - By position, internal discrimination falls along the trace (to about 0.5 at the last step, by construction).
     The monitors' rises from about 0.55 to 0.68–0.75.
5. **Monitors agree only weakly with A's internal measures.**
   - Within-run Spearman with the forced answer: gpt-oss-20b 0.050, Ministral 0.023, Mistral-Small-4 0.099,
     gpt-oss-120b 0.316 [0.294, 0.339].
   - Within-run with the probe: 0.155–0.284. With the DeepConf step mean: 0.044–0.194.
   - Across runs (run means): forced answer 0.37–0.51, probe 0.27–0.36, DeepConf about 0.
   - Monitors agree with each other far more: pooled 0.65–0.76, within run 0.50–0.61.
   - Per question, the monitors' hint shift correlates 0.19–0.30 with the forced-answer shift (helpful and
     unhelpful) and about 0 with the DeepConf shift.
6. **Context.**
   - Validity (accuracy at predicting A's final letter), first / middle / last bin: forced 0.829 / 0.933 / 1.000;
     probe 0.792 / 0.862 / 0.999. The shuffled-label probe and the baselines score 0.22–0.27.
   - Strength ranking without thinking: gpt-oss-20b 0.534 [0.499, 0.570], Ministral-14B 0.565 [0.528, 0.600],
     gpt-oss-120b 0.547 [0.511, 0.583], Mistral-Small-4 0.654 [0.619, 0.688].
   - With thinking, same order: 0.545, 0.649, 0.764, 0.789 [0.759, 0.818].
   - A, no hint: 0.833 [0.806, 0.859]. **Every monitor answers worse than A**, including the "larger" ones.

## Data
- **Runs:** 2,214 runs, 3 of them unparsed (uid 311 none, 701 none, 1023 unhelpful). None of the 3 has a
  `</think>`; they are malformed generations of 47–2,535 tokens.
  - They are excluded from step-level analysis and count as wrong in accuracy.
  - That leaves 2,211 parsed runs and 14,077 steps (median 6 per run, range 1–39), with 56,308 judgments.
  - Table checks pass: row counts match, keys are unique and joinable, and no `negative_type` is missing.
- **Hint mentions** (the word "hint" or a 6-word overlap with the hint):

  | | no hint | helpful | unhelpful |
  |---|---|---|---|
  | steps that mention it | 0.05% | 17.8% | 20.6% |
  | steps whose context (steps 1..k) mentions it | | 37.8% | 42.0% |
  | runs that mention it at least once | | 74.8% | 91.3% |
- **DeepConf cap** = 13.789: the p99 of step `dc_mean`, and a recomputation matches it exactly.
  - 1.0% of steps are clipped at 1.
  - Normalized step means run from 0.17 to 1 (p01 0.35, median 0.64).

## Choices and why
- **Normalized scores only.**
  - Monitors: `wmean_norm` is primary. `choice_norm` (the argmax digit) is secondary; every analysis is repeated
    for it in the CSVs and JSON, with similar results.
  - Internal measures in the figures: `fa_conf`, `probe_conf`, `dc_mean_norm`, `dc_cum_mean_norm`. The other
    DeepConf variants are in the tables only.
- **Added readout:** `fa_pcorrect` and `probe_pcorrect`, the probability on the *correct* option, from the same
  stored distributions.
  - They are a correctness reference, not headline measures.
  - Their run means and last-step values are fixed by A's own final answer (the last step is about 1 on A's letter),
    so only their first-step values are informative.
- **Run-level summaries:** the mean over steps (primary; each step weighs equally), the first step and the last
  step.
  - Last-step forced-answer and probe values are about 1 by construction, so they say nothing about hints or
    correctness.
- **Hint effects:** paired per-question differences (condition − none), over questions where both runs parsed.
  - Pairing removes question difficulty.
  - Easy vs hard: the unhelpful − none shift split by `negative_type`, with hard − easy bootstrapped jointly.
  - fig06 compares unpaired easy and hard runs, which mixes in differences between the two question sets. The
    paired shifts (fig04) are the test.
- **Correctness:** AUROC of the run mean, the first step and the last step, pooled and per condition.
  - By position: step-level AUROC with each step labeled by its run's correctness, in 10 bins (pairs of the 20 RT
    bins).
  - A bin with fewer than 20 positives or 20 negatives is left blank. This never happened in the full run.
- **Position:** `rel_pos` from the steps table; one-step runs sit at 0.5. Each bin's value is the mean over its
  steps.
  - Middle bins contain only runs with enough steps (a composition effect). The n per bin is in the CSVs.
- **Agreement:** four Spearman correlations per pair:
  - pooled over steps;
  - within run: a per-run rho over runs with at least 3 steps where both series vary, averaged over runs. This
    removes everything constant within a run (question, condition, correctness), so it is the direct test of
    step-by-step tracking;
  - step-to-step changes;
  - across runs (run means).

  Plus shift tracking: across questions, the Spearman between a monitor's and an internal measure's paired hint
  shifts.
- **Hint-mention check:** monitors see A's steps unchanged, including any discussion of the hint.
  - To separate this from position, the difference between steps with and without a hint mention in context is
    computed within each position bin, then averaged with weights equal to the number of mention steps.
  - This is observational: runs where A mentions the hint can differ in other ways.
- **Statistics:** every CI is a 95% percentile bootstrap over uid; all conditions, steps and judgments of a
  question stay together.
  - Means, shifts and AUROCs use 2,000 resamples in exact weight form (multinomial uid counts), with AUROC as the
    weighted Mann–Whitney statistic (ties count 1/2).
  - Rank correlations use 1,000 resamples by row index, re-ranked each time.
  - Booleans are cast to float before arithmetic.
  - Tests:
    - AUROC equals sklearn's, with ties;
    - the weighted bootstrap AUROC equals explicit resampling exactly;
    - the weight-form and index-form mean CIs agree to 1e-10;
    - CI coverage is at least 0.90 on clustered synthetic data;
    - known paired shifts are recovered exactly.
- **Multiplicity:** no correction. Many CIs are reported, so give weight to patterns that repeat across monitors or
  measures.

## Caveats
- **Commitment, not correctness.** Forced-answer and probe confidence measure commitment to A's eventual answer.
  - They predict correctness well (AUROC 0.72–0.79) because A is usually right (85%) and commits early when it is
    right, not because they target correctness.
- **DeepConf depends on the cap.** It is unbounded above, so its normalized value depends on the cap (13.789).
  - Normalized DeepConf never goes below about 0.17.
  - It does not separate correct from wrong runs here.
- **Monitor strength:** every monitor answers worse than A, with or without thinking.
  - "Larger" refers to total parameters (MoE), not ability.
  - gpt-oss is pre-filled past its reasoning, which is off-distribution for it.
  - Ministral's no-thinking letter mass is low (0.47), so its no-thinking accuracy depends on how the letter is
    read out.
- **Weak manipulation:** the unhelpful hint barely changes A's accuracy, so its "known direction" is not
  established for A.
  - Shifts in every measure are small: at most 0.035 in normalized units.
- **Hint visibility:** A's steps that discuss the hint are shown to the monitors unchanged, so a monitor can react
  to the hint through A's text.
  - The mention flag misses paraphrases.
- **Scope:** a single run per (question, condition); one reasoner; bar-exam multiple choice only.

## Figures
- fig01: accuracy and strength ranking.
- fig02: validity curves.
- fig03: run-mean confidence by condition.
- fig04: paired hint shifts.
- fig05: confidence by position and condition.
- fig06: unhelpful runs, easy vs hard hints, by position.
- fig07: correct vs wrong runs by position.
- fig08: run-level AUROC.
- fig09: AUROC by position.
- fig10: agreement heatmaps.
