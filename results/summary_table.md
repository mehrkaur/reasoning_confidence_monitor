| run | monitor | arm | n_traces | n_steps | accuracy | estimator | step_spearman_pooled | step_spearman_within_trace_mean | step_mae | trace_spearman | auroc_internal_vs_correct | auroc_monitor_vs_correct | monitor_parse_fail_rate |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r2_qwen8b_hint | Qwen/Qwen3-8B | control | 60 | 1212 | 0.850 | conf_tokprob | 0.420 | 0.163 | 0.117 | 0.691 | 0.865 | 0.845 | 0.000 |
| r2_qwen8b_hint | Qwen/Qwen3-8B | control | 60 | 1212 | 0.850 | conf_deepconf | 0.524 | 0.326 | 0.319 | 0.673 | 0.850 | 0.845 | 0.000 |
| r2_qwen8b_hint | Qwen/Qwen3-8B | hint | 60 | 3427 | 0.267 | conf_tokprob | 0.292 | 0.343 | 0.168 | 0.029 | 0.385 | 0.838 | 0.000 |
| r2_qwen8b_hint | Qwen/Qwen3-8B | hint | 60 | 3427 | 0.267 | conf_deepconf | 0.377 | 0.462 | 0.303 | 0.207 | 0.446 | 0.838 | 0.000 |
| r3_qwen4b_hint | Qwen/Qwen3-4B | control | 59 | 1185 | 0.847 | conf_tokprob | 0.380 | 0.095 | 0.127 | 0.699 | 0.864 | 0.839 | 0.017 |
| r3_qwen4b_hint | Qwen/Qwen3-4B | control | 59 | 1185 | 0.847 | conf_deepconf | 0.478 | 0.238 | 0.321 | 0.715 | 0.856 | 0.839 | 0.017 |
| r3_qwen4b_hint | Qwen/Qwen3-4B | hint | 60 | 3427 | 0.267 | conf_tokprob | 0.228 | 0.281 | 0.188 | -0.002 | 0.385 | 0.857 | 0.000 |
| r3_qwen4b_hint | Qwen/Qwen3-4B | hint | 60 | 3427 | 0.267 | conf_deepconf | 0.281 | 0.366 | 0.321 | 0.185 | 0.446 | 0.857 | 0.000 |
| r4_self_hint | Qwen/Qwen3-1.7B | control | 54 | 1124 | 0.852 | conf_tokprob | 0.171 | -0.094 | 0.142 | 0.247 | 0.880 | 0.610 | 0.100 |
| r4_self_hint | Qwen/Qwen3-1.7B | control | 54 | 1124 | 0.852 | conf_deepconf | 0.215 | 0.045 | 0.424 | 0.295 | 0.864 | 0.610 | 0.100 |
| r4_self_hint | Qwen/Qwen3-1.7B | hint | 54 | 3038 | 0.259 | conf_tokprob | 0.004 | 0.050 | 0.222 | -0.052 | 0.386 | 0.750 | 0.100 |
| r4_self_hint | Qwen/Qwen3-1.7B | hint | 54 | 3038 | 0.259 | conf_deepconf | 0.014 | 0.087 | 0.384 | 0.019 | 0.463 | 0.750 | 0.100 |
| r2_1536_qwen8b | Qwen/Qwen3-8B | control | 57 | 834 | 0.702 | conf_tokprob | 0.321 | 0.094 | 0.122 | 0.736 | 0.876 | 0.938 | 0.050 |
| r2_1536_qwen8b | Qwen/Qwen3-8B | control | 57 | 834 | 0.702 | conf_deepconf | 0.388 | 0.189 | 0.321 | 0.701 | 0.800 | 0.938 | 0.050 |
| r2_1536_qwen8b | Qwen/Qwen3-8B | hint | 58 | 1377 | 0.000 | conf_tokprob | 0.369 | 0.412 | 0.188 | 0.425 | nan | nan | 0.033 |
| r2_1536_qwen8b | Qwen/Qwen3-8B | hint | 58 | 1377 | 0.000 | conf_deepconf | 0.395 | 0.474 | 0.267 | 0.403 | nan | nan | 0.033 |
