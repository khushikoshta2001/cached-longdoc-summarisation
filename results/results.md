# Results

## ROUGE F1 (%), mean [95% bootstrap CI], and training cost

| system    |   n_test | ROUGE-1              | ROUGE-2              | ROUGE-Lsum           | dataset   |   sec_per_step |   peak_gpu_mib |   final_train_loss |   steps |
|:----------|---------:|:---------------------|:---------------------|:---------------------|:----------|---------------:|---------------:|-------------------:|--------:|
| trunc     |      200 | 38.03 [36.85, 39.19] | 11.54 [10.98, 12.12] | 34.55 [33.46, 35.62] | main      |         0.1966 |         3530.3 |             2.9613 |    1500 |
| cached    |      200 | 41.02 [39.43, 42.62] | 16.95 [16.15, 17.75] | 37.44 [35.93, 38.94] | main      |         0.9666 |         3674.6 |             2.4207 |    1500 |
| overlap   |      200 | 43.25 [41.77, 44.69] | 17.40 [16.69, 18.11] | 38.93 [37.56, 40.28] | main      |         1.1492 |         3674.6 |             2.438  |    1500 |
| fusion    |      200 | 45.45 [43.73, 47.11] | 18.48 [17.64, 19.30] | 41.97 [40.32, 43.57] | main      |         0.9759 |         3824.6 |             2.4167 |    1500 |
| cached_mn |      200 | 45.81 [44.48, 47.15] | 18.03 [16.52, 19.62] | 41.34 [40.01, 42.68] | multinews |         0.3508 |         3148.1 |             2.4495 |    1500 |
| docid     |      200 | 44.66 [43.40, 45.93] | 17.08 [15.64, 18.59] | 40.12 [38.86, 41.42] | multinews |         0.3544 |         3149.6 |             2.4523 |    1500 |

## Paired comparisons (A - B, ROUGE points)

| A       | B         | metric    |   diff |     lo |     hi |      p |   n |   p_holm | significant_after_holm   |
|:--------|:----------|:----------|-------:|-------:|-------:|-------:|----:|---------:|:-------------------------|
| cached  | trunc     | rouge1    |  2.988 |  1.137 |  4.748 | 0.002  | 200 |   0.014  | True                     |
| cached  | trunc     | rouge2    |  5.406 |  4.545 |  6.248 | 0      | 200 |   0      | True                     |
| cached  | trunc     | rougeLsum |  2.889 |  1.147 |  4.535 | 0.0012 | 200 |   0.0096 | True                     |
| overlap | cached    | rouge1    |  2.232 |  0.242 |  4.134 | 0.0254 | 200 |   0.0792 | False                    |
| overlap | cached    | rouge2    |  0.45  | -0.326 |  1.223 | 0.2712 | 200 |   0.2712 | False                    |
| overlap | cached    | rougeLsum |  1.488 | -0.351 |  3.256 | 0.118  | 200 |   0.236  | False                    |
| fusion  | cached    | rouge1    |  4.425 |  2.663 |  6.187 | 0      | 200 |   0      | True                     |
| fusion  | cached    | rouge2    |  1.528 |  0.83  |  2.236 | 0      | 200 |   0      | True                     |
| fusion  | cached    | rougeLsum |  4.532 |  2.854 |  6.199 | 0      | 200 |   0      | True                     |
| docid   | cached_mn | rouge1    | -1.151 | -1.978 | -0.341 | 0.0052 | 200 |   0.026  | True                     |
| docid   | cached_mn | rouge2    | -0.952 | -1.779 | -0.148 | 0.0198 | 200 |   0.0792 | False                    |
| docid   | cached_mn | rougeLsum | -1.218 | -2.045 | -0.415 | 0.0032 | 200 |   0.0192 | True                     |

## Memory and time vs input length

| system   |   input_tokens |   n_chunks |   peak_mib |   sec_per_step | ok    | error                                                                                                                                                                                                    |
|:---------|---------------:|-----------:|-----------:|---------------:|:------|:---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| cached   |           1024 |          2 |     1392.4 |         0.112  | True  | nan                                                                                                                                                                                                      |
| cached   |           2048 |          3 |     1557.6 |         0.1678 | True  | nan                                                                                                                                                                                                      |
| cached   |           4096 |          5 |     1570.1 |         0.284  | True  | nan                                                                                                                                                                                                      |
| cached   |           8192 |          9 |     1593.4 |         0.5212 | True  | nan                                                                                                                                                                                                      |
| cached   |          16384 |         17 |     1782.8 |         0.9955 | True  | nan                                                                                                                                                                                                      |
| cached   |          32768 |         33 |     2457.9 |         1.9562 | True  | nan                                                                                                                                                                                                      |
| cached   |          65536 |         65 |     3898.9 |         3.9036 | True  | nan                                                                                                                                                                                                      |
| naive    |           1024 |          2 |     1577.5 |         0.0831 | True  | nan                                                                                                                                                                                                      |
| naive    |           2048 |          3 |     1884.2 |         0.1282 | True  | nan                                                                                                                                                                                                      |
| naive    |           4096 |          5 |     2533.8 |         0.2221 | True  | nan                                                                                                                                                                                                      |
| naive    |           8192 |          9 |     3956.2 |         0.4148 | True  | nan                                                                                                                                                                                                      |
| naive    |          16384 |         17 |      nan   |       nan      | False | CUDA out of memory. Tried to allocate 12.00 MiB. GPU 0 has a total capacity of 23.55 GiB of which 14.31 MiB is free. Process 2024556 has 17.35 GiB memory in use. Including non-PyTorch memory, this pro |
