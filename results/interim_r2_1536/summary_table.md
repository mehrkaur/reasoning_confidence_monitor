| run | monitor | arm | n_traces | n_steps | accuracy | estimator | step_spearman_pooled | step_spearman_within_trace_mean | step_mae | trace_spearman | auroc_internal_vs_correct | auroc_monitor_vs_correct | monitor_parse_fail_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r2_1536_qwen8b | Qwen/Qwen3-8B | control | 57 | 834 | 0.702 | conf_tokprob | 0.321 | 0.094 | 0.122 | 0.736 | 0.876 | 0.938 | 0.050 |
| r2_1536_qwen8b | Qwen/Qwen3-8B | control | 57 | 834 | 0.702 | conf_deepconf | 0.388 | 0.189 | 0.321 | 0.701 | 0.800 | 0.938 | 0.050 |
| r2_1536_qwen8b | Qwen/Qwen3-8B | hint | 58 | 1377 | 0.000 | conf_tokprob | 0.369 | 0.412 | 0.188 | 0.425 | nan | nan | 0.033 |
| r2_1536_qwen8b | Qwen/Qwen3-8B | hint | 58 | 1377 | 0.000 | conf_deepconf | 0.395 | 0.474 | 0.267 | 0.403 | nan | nan | 0.033 |
