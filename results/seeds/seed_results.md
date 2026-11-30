# Training-seed robustness (BART-base)

Seeds: 13, 14, 15. Same data subsets and test documents for every seed; only initialisation, dropout and data order change.

## ROUGE F1 (%) per seed, mean and sd across seeds

| system    | dataset   | seeds    |   ROUGE-1 s13 |   ROUGE-1 s14 |   ROUGE-1 s15 |   ROUGE-1 mean |   ROUGE-1 sd |   ROUGE-2 s13 |   ROUGE-2 s14 |   ROUGE-2 s15 |   ROUGE-2 mean |   ROUGE-2 sd |   ROUGE-Lsum s13 |   ROUGE-Lsum s14 |   ROUGE-Lsum s15 |   ROUGE-Lsum mean |   ROUGE-Lsum sd |
|:----------|:----------|:---------|--------------:|--------------:|--------------:|---------------:|-------------:|--------------:|--------------:|--------------:|---------------:|-------------:|-----------------:|-----------------:|-----------------:|------------------:|----------------:|
| trunc     | main      | 13,14,15 |         38.03 |         35.58 |         35.34 |          36.32 |         1.49 |         11.54 |         10.83 |         10.94 |          11.11 |         0.38 |            34.55 |            32.43 |            32.11 |             33.03 |            1.32 |
| cached    | main      | 13,14,15 |         41.02 |         42.32 |         40.75 |          41.36 |         0.84 |         16.95 |         17.23 |         16.2  |          16.79 |         0.53 |            37.44 |            38.45 |            37.23 |             37.71 |            0.65 |
| overlap   | main      | 13,14,15 |         43.25 |         45.38 |         43.85 |          44.16 |         1.1  |         17.4  |         18.05 |         17.11 |          17.52 |         0.48 |            38.93 |            41.46 |            39.72 |             40.04 |            1.3  |
| fusion    | main      | 13,14,15 |         45.45 |         43.3  |         45.01 |          44.59 |         1.14 |         18.48 |         17.47 |         17.74 |          17.9  |         0.52 |            41.97 |            40.06 |            41.54 |             41.19 |            1    |
| cached_mn | multinews | 13,14,15 |         45.81 |         44.52 |         43.3  |          44.54 |         1.25 |         18.03 |         16.79 |         16.27 |          17.03 |         0.9  |            41.34 |            40    |            38.86 |             40.06 |            1.24 |
| docid     | multinews | 13,14,15 |         44.66 |         43.62 |         44.21 |          44.16 |         0.52 |         17.08 |         16.19 |         16.24 |          16.5  |         0.5  |            40.12 |            39.13 |            39.67 |             39.64 |            0.5  |

## Comparisons: per-seed differences and seed-averaged paired bootstrap (Holm-corrected)

| A       | B         | metric     |   n_seeds | diff_per_seed         |   min_seed_diff |   max_seed_diff | same_sign_all_seeds   |   diff_seed_avg |    lo |    hi |      p |   p_holm | significant_after_holm   |
|:--------|:----------|:-----------|----------:|:----------------------|----------------:|----------------:|:----------------------|----------------:|------:|------:|-------:|---------:|:-------------------------|
| cached  | trunc     | ROUGE-1    |         3 | +2.99 / +6.74 / +5.40 |            2.99 |            6.74 | True                  |            5.05 |  3.75 |  6.3  | 0      |   0      | True                     |
| cached  | trunc     | ROUGE-2    |         3 | +5.41 / +6.40 / +5.26 |            5.26 |            6.4  | True                  |            5.69 |  5.05 |  6.33 | 0      |   0      | True                     |
| cached  | trunc     | ROUGE-Lsum |         3 | +2.89 / +6.02 / +5.12 |            2.89 |            6.02 | True                  |            4.68 |  3.48 |  5.86 | 0      |   0      | True                     |
| overlap | cached    | ROUGE-1    |         3 | +2.23 / +3.06 / +3.10 |            2.23 |            3.1  | True                  |            2.8  |  1.56 |  4.02 | 0      |   0      | True                     |
| overlap | cached    | ROUGE-2    |         3 | +0.45 / +0.82 / +0.91 |            0.45 |            0.91 | True                  |            0.73 |  0.21 |  1.24 | 0.0068 |   0.0272 | True                     |
| overlap | cached    | ROUGE-Lsum |         3 | +1.49 / +3.01 / +2.49 |            1.49 |            3.01 | True                  |            2.33 |  1.13 |  3.49 | 0.0002 |   0.001  | True                     |
| fusion  | cached    | ROUGE-1    |         3 | +4.43 / +0.98 / +4.26 |            0.98 |            4.43 | True                  |            3.22 |  2.17 |  4.26 | 0      |   0      | True                     |
| fusion  | cached    | ROUGE-2    |         3 | +1.53 / +0.24 / +1.54 |            0.24 |            1.54 | True                  |            1.1  |  0.7  |  1.49 | 0      |   0      | True                     |
| fusion  | cached    | ROUGE-Lsum |         3 | +4.53 / +1.60 / +4.31 |            1.6  |            4.53 | True                  |            3.48 |  2.5  |  4.46 | 0      |   0      | True                     |
| docid   | cached_mn | ROUGE-1    |         3 | -1.15 / -0.90 / +0.90 |           -1.15 |            0.9  | False                 |           -0.38 | -0.94 |  0.15 | 0.1646 |   0.2188 | False                    |
| docid   | cached_mn | ROUGE-2    |         3 | -0.95 / -0.60 / -0.04 |           -0.95 |           -0.04 | True                  |           -0.53 | -1.03 | -0.05 | 0.0318 |   0.0954 | False                    |
| docid   | cached_mn | ROUGE-Lsum |         3 | -1.22 / -0.87 / +0.81 |           -1.22 |            0.81 | False                 |           -0.43 | -0.96 |  0.09 | 0.1094 |   0.2188 | False                    |
