# Drop episode model comparison

## Cohort

| Stage | Count |
| --- | ---: |
| Raw catalog titles | 17,562 |
| Raw catalog tv titles | 4,996 |
| Raw interactions | 1,048,575 |
| Raw dropped interactions | 40,305 |
| Excluded unmatched title drops | 0 |
| Excluded non tv drops | 3,088 |
| Tv history entries | 734,172 |
| Tv drops before label filters | 37,217 |
| Excluded episode zero | 6,353 |
| Excluded invalid watched episodes | 0 |
| Excluded missing or invalid episode count | 0 |
| Quarantined above episode count | 5 |
| Training rows | 30,859 |
| Training users | 2,102 |
| Training titles | 2,655 |

The target has a median of 3, a 95th percentile of 26, and a maximum of 905 episodes. The cohort contains 15,978 rows in 1–3, 11,481 rows in 4–12, 3,400 rows in 13+.

The profile for each drop uses the viewer's other TV entries across all viewing statuses. Episode-zero and out-of-range drops do not inform drop timing or slow-start behavior. The source has no interaction timestamps, so leave-one-out still allows other entries made after the drop. Catalog scores are snapshot values with unknown timing relative to each outcome. These benchmarks estimate drop timing among viewers who dropped.

## Evaluation

Both evaluations use five disjoint group folds from `GroupKFold`. The user split holds out users and the title split holds out shows. All preprocessing was fitted inside each fold. Metrics pool the out-of-fold predictions in episode units. Bucketed MAE uses the observed drop episode. Sparse MAE uses viewers with fewer than 10 other TV entries (8 rows). Treat the sparse result as a diagnostic given the sample size.

The feature contract uses score, episode count, release year, normalized genres, viewer profile buckets, and length fit. It preserves missing source values as NaN before model preprocessing. Title and user identifiers, viewing status, post-drop progress and catalog engagement counts are excluded from the model matrix.

### Unseen users

| Candidate | MAE | Median AE | RMSE | 1–3 MAE | 4–12 MAE | 13+ MAE | Sparse MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy median | 8.434 | 2.000 | 38.369 | 1.221 | 3.452 | 59.157 | 30.500 |
| Ridge raw | 7.985 | 2.866 | 28.047 | 3.966 | 4.821 | 37.559 | 66.300 |
| Ridge log1p | 9.203 | 2.027 | 85.552 | 2.162 | 3.254 | 62.379 | 59.459 |
| Random Forest log1p | 7.014 | 1.862 | 30.285 | 2.022 | 3.533 | 42.231 | 39.406 |
| Extra Trees log1p | 7.038 | 1.865 | 30.347 | 2.010 | 3.508 | 42.592 | 39.631 |
| HistGB absolute | 6.920 | 1.909 | 29.006 | 2.055 | 3.837 | 40.189 | 53.819 |
| HistGB squared log1p | 7.001 | 1.878 | 30.241 | 1.993 | 3.537 | 42.236 | 41.222 |
| HistGB absolute tuned | 6.931 | 1.896 | 29.643 | 2.001 | 3.708 | 40.984 | 47.612 |
| HistGB squared log1p tuned | 6.975 | 1.878 | 30.269 | 1.979 | 3.508 | 42.165 | 40.146 |

### Unseen titles

| Candidate | MAE | Median AE | RMSE | 1–3 MAE | 4–12 MAE | 13+ MAE | Sparse MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy median | 8.434 | 2.000 | 38.369 | 1.221 | 3.452 | 59.157 | 30.500 |
| Ridge raw | 8.000 | 2.886 | 28.242 | 3.941 | 4.843 | 37.737 | 57.509 |
| Ridge log1p | 9.821 | 2.029 | 106.350 | 2.249 | 3.359 | 67.226 | 58.219 |
| Random Forest log1p | 7.180 | 1.865 | 31.859 | 1.952 | 3.436 | 44.392 | 44.168 |
| Extra Trees log1p | 7.273 | 1.864 | 33.430 | 1.861 | 3.353 | 45.942 | 39.050 |
| HistGB absolute | 6.975 | 1.899 | 29.251 | 2.045 | 3.806 | 40.842 | 57.052 |
| HistGB squared log1p | 7.121 | 1.871 | 30.955 | 1.959 | 3.465 | 43.723 | 42.981 |
| HistGB absolute tuned | 6.975 | 1.883 | 29.659 | 2.009 | 3.736 | 41.246 | 54.976 |
| HistGB squared log1p tuned | 7.096 | 1.876 | 30.726 | 1.973 | 3.450 | 43.489 | 49.301 |

### Candidate settings

Fixed model seed 42. Ridge uses alpha 10 and fold-local scaling. Random Forest and Extra Trees use 64 trees, depth 14, minimum leaf size 6 and a 70% feature sample. All HistGB runs use 140 iterations with early stopping disabled. The untuned runs use learning rate 0.1, 31 maximum leaves, no depth cap, minimum leaf size 20 and L2 of 0. The tuned absolute-error run uses rate 0.05, 15 leaves, depth 4 and L2 of 1. The tuned squared-error run uses rate 0.06, 31 leaves, depth 6, minimum leaf size 30 and L2 of 0.5.

## Selected model

**HistGB absolute** ranked first on the equally weighted mean of the two overall MAEs (6.947 episodes). The runner-up was HistGB absolute tuned (6.953). Average 1–3 and 4–12 bucket MAE across both splits breaks a tie on overall MAE.

The winner’s 1–3 and 4–12 MAEs were 2.055 and 3.837 on unseen users, and 2.045 and 3.806 on unseen titles. It was refitted on all 30,859 rows and exported to `models/drop_predictor.joblib`.

Candidate selection and reported performance use the same group folds. An additional holdout is needed for a selection-independent performance estimate. The title split evaluates historical metadata for unseen shows. It can share users across folds, so precomputed viewer profiles can include other drops from held-out titles. The missing-genre stress check below approximates one live payload gap.

## Error analysis and sparse inputs

| Observed drop | Rows | Title-fold median signed error | Title-fold P90 absolute error |
| --- | ---: | ---: | ---: |
| 1–3 | 15,978 | +1.165 | 3.250 |
| 4–12 | 11,481 | -2.344 | 6.632 |
| 13+ | 3,400 | -13.147 | 91.915 |

Signed error is prediction minus observed episode. Positive values indicate late estimates. The exported pipeline enforces a minimum of 1 episode.

- Masking all genre fields on the title validation folds gave the winner an MAE of 7.136 episodes (6.975 with the original inputs).
- Smoke check of the refitted pipeline with default manual profile values gave 4.492 episodes on a populated 12-episode payload and 3.655 with all title metadata missing. These payloads have no observed outcome.

## Held-out permutation importance

Increase in MAE after shuffling one input at a time in 3,000 rows sampled from the first unseen-title fold. Three permutations per input. Related inputs can share importance, and negative estimates can occur on this sample.

| Feature | Mean increase in MAE | Standard deviation |
| --- | ---: | ---: |
| `episode_count` | +5.256 | 0.062 |
| `airing_year` | +0.284 | 0.008 |
| `user_completion_rate` | +0.254 | 0.033 |
| `genre_adventure` | +0.173 | 0.015 |
| `score` | +0.145 | 0.032 |
| `user_avr_drop_ep` | +0.116 | 0.012 |
| `drops_slow_start` | +0.099 | 0.012 |
| `genre_action` | +0.021 | 0.004 |
| `genre_shounen` | +0.019 | 0.001 |
| `genre_comedy` | +0.010 | 0.003 |

## Feature Ablation

All trials use the original 30,859 rows, their original order, the same five user and five title folds, and the same absolute-error HistGradientBoosting settings. Each trial adds features to the existing inputs. The rerun baseline was verified against the saved benchmark before scoring additions.

- `cour_count` approximates the number of 13-episode blocks. `is_long_running` flags series above 50 episodes. `log_episode_count` represents relative changes in series length.
- `genre_count` counts recognized genre labels and stays missing if none are known. `score_missing_flag` marks an unavailable score.
- `short_run_slow_start` marks a series of at most 13 episodes paired with a viewer who tends to drop slow starts. It stays missing if either input is unknown.

The keep rule requires at least 0.001 episodes of improvement in mean MAE across the two splits, with no increase in either split's MAE at full precision. Median AE is reported separately.

| Feature set | Unseen-user MAE | Unseen-user Median AE | Unseen-title MAE | Unseen-title Median AE | Decision |
| --- | ---: | ---: | ---: | ---: | --- |
| Current features | 6.9197 | 1.9092 | 6.9750 | 1.8990 | Kept |
| + `cour_count` | 6.9197 | 1.9092 | 6.9750 | 1.8990 | Rejected |
| + `is_long_running` | 6.9197 | 1.9092 | 6.9750 | 1.8990 | Rejected |
| + `log_episode_count` | 6.9197 | 1.9092 | 6.9750 | 1.8990 | Rejected |
| + `genre_count` | 6.9093 | 1.9089 | 7.0210 | 1.8959 | Rejected |
| + `score_missing_flag` | 6.9197 | 1.9092 | 6.9750 | 1.8990 | Rejected |
| + `short_run_slow_start` | 6.9354 | 1.9047 | 6.9796 | 1.8956 | Rejected |
| + Scheduling pair | 6.9197 | 1.9092 | 6.9750 | 1.8990 | Rejected |
| + All six | 6.9437 | 1.9083 | 6.9838 | 1.8958 | Rejected |

Baseline training CSV SHA-256 `a0af04220aa9a85112dde2bfb92ec6fba436f1fc27a6dd045799d6937270722f`.
