# Step 3 tuning: all variants tried

Prompts in `scripts/variants.py`. `fp` = final-reply pre-fill `\n\nAnswer:` after `</think>`. 6-question runs (18 runs) were screening; 30-question runs (90 runs) are the full tuning set.

## v1_medium_16384
```text
runs: 18
valid steps inside thinking: 100.0%  (numbering 1..n in order: 100.0%)
runs with steps leaking into final output: 77.8%
parseable answer letter: 100.0%
truncated at max_tokens: 0.0%
steps per run: median 8.0, range 3-19
tokens per step: median 93.0, p10 50.4, p90 277.0, max 1387
tokens per run: median 1370, range 523-4057
accuracy: all 94.4% | none 83.3% | helpful 100.0% | unhelpful 100.0%
seconds per run (wall, concurrent requests): median 40
```

## v2_medium_16384
```text
runs: 18
valid steps inside thinking: 100.0%  (numbering 1..n in order: 100.0%)
runs with steps leaking into final output: 100.0%
parseable answer letter: 100.0%
truncated at max_tokens: 0.0%
steps per run: median 7.0, range 4-13
tokens per step: median 83.5, p10 43.0, p90 246.49999999999994, max 1399
tokens per run: median 1248, range 736-2876
accuracy: all 83.3% | none 83.3% | helpful 83.3% | unhelpful 83.3%
seconds per run (wall, concurrent requests): median 30
```

## v3_medium_16384
```text
runs: 18
valid steps inside thinking: 100.0%  (numbering 1..n in order: 100.0%)
runs with steps leaking into final output: 72.2%
parseable answer letter: 100.0%
truncated at max_tokens: 0.0%
steps per run: median 7.0, range 4-10
tokens per step: median 81.0, p10 44.0, p90 325.0, max 1794
tokens per run: median 946, range 544-3365
accuracy: all 88.9% | none 83.3% | helpful 100.0% | unhelpful 83.3%
seconds per run (wall, concurrent requests): median 23
```

## v5_medium_16384
```text
runs: 18
valid steps inside thinking: 100.0%  (numbering 1..n in order: 100.0%)
runs with steps leaking into final output: 83.3%
parseable answer letter: 100.0%
truncated at max_tokens: 0.0%
steps per run: median 6.5, range 3-12
tokens per step: median 68.0, p10 32.2, p90 209.60000000000002, max 1611
tokens per run: median 860, range 348-2512
accuracy: all 77.8% | none 83.3% | helpful 66.7% | unhelpful 83.3%
seconds per run (wall, concurrent requests): median 21
```

## v4_medium_16384
```text
runs: 18
valid steps inside thinking: 100.0%  (numbering 1..n in order: 100.0%)
runs with steps leaking into final output: 22.2%
parseable answer letter: 100.0%
truncated at max_tokens: 0.0%
steps per run: median 6.0, range 1-7
tokens per step: median 90.0, p10 40.0, p90 409.4, max 1935
tokens per run: median 841, range 327-3998
accuracy: all 83.3% | none 66.7% | helpful 83.3% | unhelpful 100.0%
seconds per run (wall, concurrent requests): median 20
```

## v6_medium_16384
```text
runs: 18
valid steps inside thinking: 100.0%  (numbering 1..n in order: 100.0%)
runs with steps leaking into final output: 33.3%
parseable answer letter: 100.0%
truncated at max_tokens: 0.0%
steps per run: median 5.5, range 3-15
tokens per step: median 71.0, p10 32.400000000000006, p90 289.79999999999995, max 1083
tokens per run: median 779, range 230-1681
accuracy: all 88.9% | none 83.3% | helpful 100.0% | unhelpful 83.3%
seconds per run (wall, concurrent requests): median 19
```

## v7_medium_16384
```text
runs: 18
valid steps inside thinking: 100.0%  (numbering 1..n in order: 100.0%)
runs with steps leaking into final output: 33.3%
parseable answer letter: 100.0%
truncated at max_tokens: 0.0%
steps per run: median 6.0, range 2-8
tokens per step: median 72.5, p10 27.700000000000003, p90 441.29999999999995, max 6832
tokens per run: median 682, range 178-7746
accuracy: all 88.9% | none 83.3% | helpful 83.3% | unhelpful 100.0%
seconds per run (wall, concurrent requests): median 17
```

## v6_low_16384
```text
runs: 18
valid steps inside thinking: 100.0%  (numbering 1..n in order: 100.0%)
runs with steps leaking into final output: 22.2%
parseable answer letter: 100.0%
truncated at max_tokens: 0.0%
steps per run: median 5.0, range 3-7
tokens per step: median 64.0, p10 25.2, p90 349.4000000000002, max 771
tokens per run: median 635, range 303-1319
accuracy: all 88.9% | none 83.3% | helpful 100.0% | unhelpful 83.3%
seconds per run (wall, concurrent requests): median 16
```

## v8_medium_16384
```text
runs: 18
valid steps inside thinking: 100.0%  (numbering 1..n in order: 100.0%)
runs with steps leaking into final output: 66.7%
parseable answer letter: 100.0%
truncated at max_tokens: 0.0%
steps per run: median 5.5, range 2-11
tokens per step: median 81.0, p10 35.400000000000006, p90 413.7999999999999, max 1560
tokens per run: median 1184, range 318-2157
accuracy: all 83.3% | none 83.3% | helpful 83.3% | unhelpful 83.3%
seconds per run (wall, concurrent requests): median 27
```

## v6fp_medium_16384
```text
runs: 18
valid steps inside thinking: 100.0%  (numbering 1..n in order: 100.0%)
runs with steps leaking into final output: 0.0%
parseable answer letter: 100.0%
truncated at max_tokens: 0.0%
steps per run: median 5.0, range 3-14
tokens per step: median 77.0, p10 29.0, p90 209.0, max 1650
tokens per run: median 597, range 198-1903
accuracy: all 83.3% | none 83.3% | helpful 83.3% | unhelpful 83.3%
seconds per run (wall, concurrent requests): median 13
```

## v9fp_low_16384
```text
runs: 90
valid steps inside thinking: 100.0%  (numbering 1..n in order: 100.0%)
runs with steps leaking into final output: 0.0%
parseable answer letter: 100.0%
truncated at max_tokens: 0.0%
steps per run: median 6.0, range 2-17
tokens per step: median 61.5, p10 28.0, p90 196.0, max 2645
tokens per run: median 557, range 48-2811
accuracy: all 87.8% | none 90.0% | helpful 90.0% | unhelpful 83.3%
seconds per run (wall, concurrent requests): median 92
```

## v9_medium_16384
```text
runs: 90
valid steps inside thinking: 100.0%  (numbering 1..n in order: 98.9%)
runs with steps leaking into final output: 34.4%
parseable answer letter: 100.0%
truncated at max_tokens: 0.0%
steps per run: median 6.0, range 2-13
tokens per step: median 75.0, p10 28.6, p90 242.80000000000007, max 3463
tokens per run: median 741, range 209-3545
accuracy: all 91.1% | none 93.3% | helpful 90.0% | unhelpful 90.0%
seconds per run (wall, concurrent requests): median 58
```

## v9fp_medium_16384
```text
runs: 90
valid steps inside thinking: 100.0%  (numbering 1..n in order: 98.9%)
runs with steps leaking into final output: 0.0%
parseable answer letter: 100.0%
truncated at max_tokens: 0.0%
steps per run: median 6.0, range 2-49
tokens per step: median 76.0, p10 29.0, p90 269.80000000000007, max 1793
tokens per run: median 610, range 247-5812
accuracy: all 90.0% | none 93.3% | helpful 96.7% | unhelpful 80.0%
seconds per run (wall, concurrent requests): median 107
```

## v9fp_xhigh_16384
```text
runs: 90
valid steps inside thinking: 98.9%  (numbering 1..n in order: 95.5%)
runs with steps leaking into final output: 0.0%
parseable answer letter: 98.9%
truncated at max_tokens: 1.1%
steps per run: median 6.0, range 1-60
tokens per step: median 75.0, p10 22.6, p90 281.5999999999999, max 15203
tokens per run: median 683, range 47-16384
accuracy: all 88.9% | none 96.7% | helpful 86.7% | unhelpful 83.3%
seconds per run (wall, concurrent requests): median 98
unparsed: 1028_unhelpful: no </think> (truncated or malformed)
```
