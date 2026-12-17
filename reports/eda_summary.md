# Historical data audit

The inventory and findings describe the pre-consolidation data snapshot. See the [model comparison](model_comparison.md) for the deployed pipeline’s training cohort and validation.

## Inventory

Profiled every CSV under `data/raw/` and `data/processed/` with Python 3.14.4 and pandas 3.0.3. File sizes are exact bytes. Row counts exclude the header. Missingness combines pandas nulls with case-insensitive `Unknown` and whitespace-only values after trimming. Every column omitted from a missingness list is 0.00% by that definition. The zero-byte `data/raw/.gitkeep` is a directory marker with no rows or schema.

| File | Bytes | Rows | Columns |
| --- | ---: | ---: | ---: |
| `data/raw/anime.csv` | 5,662,362 | 17,562 | 35 |
| `data/raw/anime_2020_corrected.csv` | 5,677,267 | 17,562 | 35 |
| `data/raw/animelist.csv` | 18,436,187 | 1,048,575 | 5 |
| `data/processed/animelist_cleaned.csv` | 16,744,074 | 734,026 | 6 |
| `data/processed/animelist_updated.csv` | 24,057,992 | 734,026 | 7 |
| `data/processed/cleaned_anime.csv` | 1,715,330 | 7,097 | 29 |
| `data/processed/cleaned_anime_features.csv` | 1,366,241 | 7,097 | 16 |
| `data/processed/feature_list.csv` | 14,416 | 374 | 7 |
| `data/processed/phase1_training.csv` | 8,623,193 | 37,217 | 23 |

### `data/raw/anime.csv`

Columns: `MAL_ID`, `Name`, `Score`, `Genres`, `English name`, `Japanese name`, `Type`, `Episodes`, `Aired`, `Premiered`, `Producers`, `Licensors`, `Studios`, `Source`, `Duration`, `Rating`, `Ranked`, `Popularity`, `Members`, `Favorites`, `Watching`, `Completed`, `On-Hold`, `Dropped`, `Plan to Watch`, `Score-10`, `Score-9`, `Score-8`, `Score-7`, `Score-6`, `Score-5`, `Score-4`, `Score-3`, `Score-2`, `Score-1`.

Missingness: `Score` 29.27%, `Genres` 0.36%, `English name` 60.16%, `Japanese name` 0.27%, `Type` 0.21%, `Episodes` 2.94%, `Aired` 1.76%, `Premiered` 72.98%, `Producers` 44.38%, `Licensors` 77.53%, `Studios` 40.31%, `Source` 20.31%, `Duration` 3.16%, `Rating` 3.92%, `Ranked` 10.03%, `Score-10` 2.49%, `Score-9` 18.03%, `Score-8` 7.81%, `Score-7` 2.86%, `Score-6` 2.91%, `Score-5` 3.33%, `Score-4` 5.56%, `Score-3` 7.44%, `Score-2` 9.09%, `Score-1` 2.61%.

### `data/raw/anime_2020_corrected.csv`

Same 35 columns in the same order as `data/raw/anime.csv`.

Missingness matches `data/raw/anime.csv` for every column except `Episodes`, which is 0.00% here. Comparing by `MAL_ID` found 533 changed `Episodes` cells and identical values in all other columns.

### `data/raw/animelist.csv`

Columns: `user_id`, `anime_id`, `rating`, `watching_status`, `watched_episodes`.

Missingness: 0.00% in every column.

### `data/processed/animelist_cleaned.csv`

Columns: `user_id`, `anime_id`, `rating`, `watching_status`, `watched_episodes`, `episodes`.

Missingness: 0.00% in every column.

### `data/processed/animelist_updated.csv`

Columns: `user_id`, `anime_id`, `rating`, `watching_status`, `watched_episodes`, `episodes`, `airing_status`.

Missingness: 0.00% in every column.

### `data/processed/cleaned_anime.csv`

Columns: `anime_id`, `name`, `score`, `genres`, `type`, `episodes`, `members`, `completed`, `dropped`, `release_year`, `studio`, `rating`, `Duration`, `Source`, `Favorites`, `Plan to Watch`, `Premiered`, `Aired`, `airing_status`, `Score-10`, `Score-9`, `Score-8`, `Score-7`, `Score-6`, `Score-5`, `Score-4`, `Score-3`, `Score-2`, `Score-1`.

Missingness: `score` 27.60%, `genres` 0.13%, `type` 0.34%, `release_year` 1.61%, `studio` 22.74%, `rating` 5.24%, `Duration` 4.47%, `Source` 14.75%, `Premiered` 33.15%, `Aired` 1.61%, `Score-10` 3.56%, `Score-9` 15.05%, `Score-8` 9.79%, `Score-7` 4.31%, `Score-6` 3.96%, `Score-5` 4.40%, `Score-4` 6.38%, `Score-3` 7.52%, `Score-2` 8.68%, `Score-1` 3.82%.

### `data/processed/cleaned_anime_features.csv`

Columns: `anime_id`, `name`, `score`, `genres`, `rating`, `episode_count`, `member_count`, `airing_year`, `duration_minutes`, `is_source_original`, `favorites_to_members_ratio`, `ptw_ratio`, `score_std_dev`, `show_baseline_drop_rate`, `popularity_ratio`, `airing_status`.

Missingness: `genres` 0.13%, `rating` 5.24%.

### `data/processed/feature_list.csv`

Columns: `user_id`, `user_history_size`, `user_completion_rate`, `user_avr_drop_ep`, `drops_slow_start`, `length_tolerance`, `status_preference`.

Missingness: 0.00% in every column.

### `data/processed/phase1_training.csv`

Columns: `user_id`, `anime_id`, `name`, `score`, `genres`, `episode_count`, `member_count`, `airing_year`, `duration_minutes`, `is_source_original`, `favorites_to_members_ratio`, `ptw_ratio`, `score_std_dev`, `show_baseline_drop_rate`, `popularity_ratio`, `user_history_size`, `user_completion_rate`, `user_avr_drop_ep`, `drops_slow_start`, `length_tolerance`, `status_preference`, `length_fit`, `target_drop_episode`.

Missingness: 0.00% in every column.

## Drop-episode distribution

The interaction files use `watched_episodes` only for rows with `watching_status == 4`. The training table uses `target_drop_episode`. The title metadata and user profile tables have no per-viewing drop-episode target. `Dropped` and `dropped` are title-level counts, and `user_avr_drop_ep` is a profile category. All four target-bearing files have 0.00% missing labels in the measured subsets.

| File | Drop rows | Episode 0 | Episode 1 | 2–3 | 4–12 | 13–50 | 51+ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `animelist.csv` | 40,305 | 7,708 | 8,169 | 9,147 | 11,818 | 2,482 | 981 |
| `animelist_cleaned.csv` | 37,217 | 6,353 | 7,376 | 8,602 | 11,481 | 2,427 | 978 |
| `animelist_updated.csv` | 37,217 | 6,353 | 7,376 | 8,602 | 11,481 | 2,427 | 978 |
| `phase1_training.csv` | 37,217 | 6,353 | 7,376 | 8,602 | 11,481 | 2,427 | 978 |

| File | Min | P25 | Median | P75 | P90 | P95 | P99 | Max | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `animelist.csv` | 0 | 1 | 2 | 5 | 11 | 20 | 127 | 950 | 7.984 |
| `animelist_cleaned.csv` | 0 | 1 | 3 | 6 | 12 | 22 | 134 | 950 | 8.5 |
| `animelist_updated.csv` | 0 | 1 | 3 | 6 | 12 | 22 | 134 | 950 | 8.5 |
| `phase1_training.csv` | 0 | 1 | 3 | 6 | 12 | 22 | 134 | 950 | 8.5 |

- The two processed interaction files are identical on their shared columns. All 37,217 target labels in `phase1_training.csv` match a dropped row in `animelist_updated.csv` on `(user_id, anime_id, watched_episodes)`. No duplicate title IDs, profile user IDs, or interaction `(user_id, anime_id)` pairs were found within the respective files.
- The training table contains 6,353 episode-zero labels (17.07%), five above the recorded series length, and 978 at episode 51 or later (2.63%). The longest series in the table has 2,248 episodes. The serving pipeline clips predictions to at least episode 1.
- The current user profile snapshot cannot reproduce the training table. Only 3,704 of the 37,217 dropped rows match a user in the 374-row `feature_list.csv`. Of the 2,278 distinct users in training, 2,013 are absent from that snapshot. Verify artifact lineage before comparing retrained metrics.
- The cleaned catalog has 4,981 TV entries among its 7,097 rows. The interaction join filters to TV. In the cleaned catalog, 1,959 scores are missing (27.60%), and the feature builder converts missing scores to zero. The final training table contains 13 nonpositive scores.

## Leakage and training–serving skew in the audited snapshot

| Area | Finding |
| --- | --- |
| User history leakage | The audited pipeline aggregated all available interactions per viewer and joined those aggregates to each dropped interaction. The target row could contribute to `user_avr_drop_ep` and `drops_slow_start`. The earlier MAL aggregation could also include the selected title. The deployed pipeline uses leave-one-out profiles and excludes a known target MAL title at inference. The CSVs lack timestamps, so remaining history can include later interactions. |
| Title snapshot leakage | Score votes, membership, completions, and drops are catalog snapshot aggregates. Their timing relative to each target is unknown, so historical evaluation may use later engagement. Repeated titles across a user-only split can also reward memorization through `anime_id` and stable title attributes. |
| Title metadata skew | The earlier title features used duration, original-source flag, rating spread, and completion-to-member ratio. The earlier serving code used `24`, `0`, `1.05`, and `0.65` for those fields. Search omitted favorites and the serving code substituted 2% of membership. Kitsu-only search results carried fixed genres and engagement counts. |
| Drop rate and plan-to-watch skew | Training divides `dropped` by `completed + dropped`. Serving divides by `members` and clips to 0.04–0.40. The web client forwards search statistics as `stats_data`. When those fields are absent, the API substitutes 12% of members for drops and 15% for plan-to-watch. |
| Viewer feature skew | Offline profiles use TV-filtered rows and buckets `1-9` and `0`; live MAL uses `<10` and aggregates its returned list without the same TV filter. No prior drops means `early` offline and `midway` in MAL mode. No completed/watching history falls into `short` offline and defaults to `medium` in MAL mode. The training table places 36,739 rows (98.72%) in `50+`, so manual and sparse profiles need separate evaluation. |
| Prediction population | Training targets come exclusively from dropped interactions. The model estimates timing conditional on dropping. It has no training labels for the probability of finishing or continuing a show. |

## Pass 2 recommendations

1. Rebuild the user feature snapshot and merged training data from a versioned input set. Validate unique keys, join cardinality, dropped-row retention, and source hashes. Use the corrected catalog episode counts and check whether the current raw interaction extract is complete. Its 1,048,575 data rows plus header equal 1,048,576 rows.
2. Assign episode-zero labels an explicit pre-viewing category if that is the intended meaning. For an episode-1-or-later model, exclude those rows and report the resulting cohort. Quarantine the five above-length labels until checked against the title or season mapping. Keep legitimate long-series observations and report error by series length and target bucket. Compare robust loss or a log-target baseline before considering any cap.
3. Use only viewer history available before the prediction and exclude the selected interaction. Collect timestamped history and catalog snapshots for point-in-time validation. Where timestamps are unavailable, evaluate leave-one-title-out user profiles and label the result as a retrospective approximation. Keep grouped-user evaluation and add a held-out-title evaluation. Compare against a baseline without `anime_id`.
4. Share feature formulas, categories, and missing-value handling across training and serving. Preserve unknown metadata as missing with explicit availability indicators where appropriate. Normalize genres to a shared vocabulary. Start with fields verified on both the local and live catalog paths, then add duration, source, or aggregate statistics only where their inference coverage and timing are measured. Evaluate manual, MAL, fallback, and live-only inputs separately.

## Environment and current pipeline

The project venv uses Python 3.14.4 and scikit-learn 1.9.0, matching the model pin. Flask, flask-cors, requests, pandas, NumPy, joblib, scikit-learn, and pytest were present, and `pip check` passed. Neither LightGBM nor XGBoost was installed in this venv.

The current pipeline centralizes preparation and the shared feature contract in [`src/data/prepare.py`](../src/data/prepare.py). [`src/models/train.py`](../src/models/train.py) owns grouped evaluation and model export, and [`src/models/predict.py`](../src/models/predict.py) serves the deployed pipeline.
