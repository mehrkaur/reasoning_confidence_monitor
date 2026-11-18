# Colab run 1 (T4 GPU), Nov 2026

The second iteration of the step-wise CoT confidence pilot:
- **Models:** the CLAUDE.md lineup. A = Qwen3-1.7B; M_1 = Phi-4-mini; M_2 = SmolLM2-1.7B; M_3 = Qwen3-4B; M_4 = Qwen3-0.6B.
- **Question:** one hand-written bakery question (gold answer 308.7), analyzed in a single greedy run.
- **Probe:** trained on 60 GSM8K train runs.
- **Lineup check:** 10 GSM8K test questions.
- **Measures:** these use the fixes made after `../first_tests/`.

| path | what |
|---|---|
| `cot_confidence_monitoring.ipynb` | executed notebook with all outputs. It was run in Colab from the Drive folder `MyDrive/mk_experiments_colab/`, next to `utils.py` |
| `utils.py` | shared code imported by the notebook |
| `scripts/make_nb.py` | generates the notebook. Run it from this folder: `python scripts/make_nb.py`. **It overwrites the executed notebook.** |
| `scripts/step_auroc.py` | follow-up analysis: probe AUROC by step position. Run `python scripts/step_auroc.py cache/probe_runs_n60.pkl` from this folder |
| `results/pilot_summary_colab_run1.{html,pdf}` | findings report for the PI |
| `results/probe_auroc_by_step.{csv,png}` | output of `step_auroc.py` |
| `cache/` | gitignored. Holds `probe_runs_n60.pkl` (40 MB of probe-training activations), if present locally |

The next iteration, the same experiment on 2000 GSM8K questions, is in `../deltaai_scale/`.
