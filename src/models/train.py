"""Compare v2 regressors on unseen users and titles, then export one pipeline."""

import argparse
import json
import os
import pickle
from time import perf_counter

# Set these before importing numerical libraries so repeated fits can share the CPU.
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from src.data.prepare import (
    COHORT_PATH, FEATURE_COLUMNS, GENRE_COLUMNS, GENRE_VOCABULARY, GROUP_COLUMNS, MODEL_CATEGORICAL,
    MODEL_NUMERIC, PROFILE_CATEGORIES, ROOT, TARGET, TRAINING_PATH, build_feature_row, sha256_file,
)


MODEL_PATH = ROOT / "models/drop_predictor.joblib"
METADATA_PATH = ROOT / "models/metadata.json"
REPORT_PATH = ROOT / "reports/model_comparison.md"
SEED = 42
N_SPLITS = 5
ABLATION_SECTION = "## Feature Ablation"
MIN_ABLATION_GAIN = 0.001
METRIC_NAMES = ["MAE", "Median AE", "RMSE", "1–3 MAE", "4–12 MAE", "13+ MAE", "Sparse MAE"]
MANUAL_PROFILE = {
    "user_history_size": "10-50",
    "user_completion_rate": "medium",
    "user_avr_drop_ep": "midway",
    "drops_slow_start": 0,
    "length_tolerance": "long",
    "status_preference": "completed",
}


def build_pipeline(estimator, *, log_target=False, scale=False, numeric_columns=MODEL_NUMERIC):
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="missing")),
        ("encode", OneHotEncoder(
            categories=[[*PROFILE_CATEGORIES[col], "missing"] for col in MODEL_CATEGORICAL],
            handle_unknown="ignore",
            sparse_output=False,
        )),
    ])
    preprocessing = ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), list(numeric_columns)),
        ("profile", categorical, list(MODEL_CATEGORICAL)),
    ])

    # Inverse steps run in reverse order: undo log1p if used, then clip to 1.
    target_steps = [("floor", FunctionTransformer(
        inverse_func=np.clip, inv_kw_args={"a_min": 1.0, "a_max": None}, check_inverse=False,
    ))]
    if log_target:
        target_steps.append(("log1p", FunctionTransformer(func=np.log1p, inverse_func=np.expm1)))
    return Pipeline([
        ("features", preprocessing),
        ("regression", TransformedTargetRegressor(regressor=estimator, transformer=Pipeline(target_steps))),
    ])


def _absolute_histogram():
    return HistGradientBoostingRegressor(loss="absolute_error", max_iter=140, early_stopping=False, random_state=SEED)


def candidates():
    tree_settings = {
        "n_estimators": 64, "max_depth": 14, "min_samples_leaf": 6, "max_features": 0.7,
        "random_state": SEED, "n_jobs": 4,
    }
    hist = {"max_iter": 140, "early_stopping": False, "random_state": SEED}
    smooth = {"max_depth": 4, "max_leaf_nodes": 15, "learning_rate": 0.05, "l2_regularization": 1.0}
    deep = {
        "max_depth": 6, "max_leaf_nodes": 31, "learning_rate": 0.06,
        "l2_regularization": 0.5, "min_samples_leaf": 30,
    }
    return {
        "Dummy median": build_pipeline(DummyRegressor(strategy="median")),
        "Ridge raw": build_pipeline(Ridge(alpha=10.0), scale=True),
        "Ridge log1p": build_pipeline(Ridge(alpha=10.0), scale=True, log_target=True),
        "Random Forest log1p": build_pipeline(RandomForestRegressor(**tree_settings), log_target=True),
        "Extra Trees log1p": build_pipeline(ExtraTreesRegressor(**tree_settings), log_target=True),
        "HistGB absolute": build_pipeline(_absolute_histogram()),
        "HistGB squared log1p": build_pipeline(
            HistGradientBoostingRegressor(loss="squared_error", **hist), log_target=True,
        ),
        "HistGB absolute tuned": build_pipeline(
            HistGradientBoostingRegressor(loss="absolute_error", **hist, **smooth),
        ),
        "HistGB squared log1p tuned": build_pipeline(
            HistGradientBoostingRegressor(loss="squared_error", **hist, **deep), log_target=True,
        ),
    }


def _mae(errors):
    return float(errors.mean()) if errors.size else None


def _buckets(y):
    return {"1–3": y <= 3, "4–12": (y > 3) & (y <= 12), "13+": y > 12}


def _metrics(y, prediction, sparse):
    errors = np.abs(y - prediction)
    return {
        "MAE": _mae(errors),
        "Median AE": float(np.median(errors)),
        "RMSE": float(np.sqrt(np.mean(errors ** 2))),
        **{f"{label} MAE": _mae(errors[mask]) for label, mask in _buckets(y).items()},
        "Sparse MAE": _mae(errors[sparse]),
    }


def _group_folds(dataset, features, y):
    splitter = GroupKFold(n_splits=N_SPLITS)
    return {key: list(splitter.split(features, y, dataset[key])) for key in GROUP_COLUMNS}


def _evaluate(pipeline, features, y, folds, sparse_title_features=None):
    predictions = np.empty_like(y, dtype=float)
    sparse_title_predictions = np.empty_like(y, dtype=float) if sparse_title_features is not None else None
    for train_index, test_index in folds:
        fitted = clone(pipeline).fit(features.iloc[train_index], y[train_index])
        predictions[test_index] = fitted.predict(features.iloc[test_index])
        if sparse_title_predictions is not None:
            sparse_title_predictions[test_index] = fitted.predict(sparse_title_features.iloc[test_index])
    return predictions, sparse_title_predictions


def _selection_key(metrics):
    groups = list(metrics.values())
    return (
        float(np.mean([group["MAE"] for group in groups])),
        float(np.mean([group[bucket] for group in groups for bucket in ("1–3 MAE", "4–12 MAE")])),
    )


def _feature_importance(pipeline, features, y, first_title_fold):
    fit_index, test_index = first_title_fold
    fit = clone(pipeline).fit(features.iloc[fit_index], y[fit_index])
    rng = np.random.default_rng(SEED)
    sample = rng.choice(test_index, size=min(len(test_index), 3000), replace=False)
    result = permutation_importance(
        fit, features.iloc[sample], y[sample], scoring="neg_mean_absolute_error",
        n_repeats=3, random_state=SEED,
    )
    ranking = sorted(zip(FEATURE_COLUMNS, result.importances_mean, result.importances_std, strict=True),
                     key=lambda item: item[1], reverse=True)
    return ranking[:10], len(sample)


def _model_settings(pipeline):
    regression = pipeline.named_steps["regression"]
    return {
        "estimator": type(regression.regressor).__name__,
        "target": "log1p" if "log1p" in regression.transformer.named_steps else "raw",
        "parameters": regression.regressor.get_params(deep=False),
    }


def _cell(value):
    return "—" if value is None else f"{value:.3f}"


def _append_metrics_table(lines, results, group):
    lines.extend([
        "| Candidate | " + " | ".join(METRIC_NAMES) + " |",
        "| --- | " + " | ".join(["---:"] * len(METRIC_NAMES)) + " |",
    ])
    for name, scores in results.items():
        lines.append(f"| {name} | " + " | ".join(_cell(scores[group][metric]) for metric in METRIC_NAMES) + " |")


def write_report(metadata, y, predictions, importances, importance_rows, manual_predictions):
    counts = metadata["cohort"]["counts"]
    results = metadata["cv_metrics"]
    winner = metadata["winner"]
    ranked = sorted(results, key=lambda name: _selection_key(results[name]))
    lines = [
        "# Drop episode model comparison",
        "",
        "## Cohort",
        "",
        "| Stage | Count |",
        "| --- | ---: |",
        *(f"| {label.replace('_', ' ').capitalize()} | {count:,} |" for label, count in counts.items()),
        "",
        f"The target has a median of {np.median(y):.0f}, a 95th percentile of {np.quantile(y, .95):.0f}, "
        f"and a maximum of {y.max():.0f} episodes. The cohort contains "
        + ", ".join(f"{int(mask.sum()):,} rows in {label}" for label, mask in _buckets(y).items()) + ".",
        "",
        "The profile for each drop uses the viewer's other TV entries across all viewing statuses. "
        "Episode-zero and out-of-range drops do not inform drop timing or slow-start behavior. "
        "The source has no interaction timestamps, so leave-one-out still allows other entries made after "
        "the drop. Catalog scores are snapshot values with unknown timing relative to each outcome. "
        "These benchmarks estimate drop timing among viewers who dropped.",
        "",
        "## Evaluation",
        "",
        "Both evaluations use five disjoint group folds from `GroupKFold`. The user split holds out users "
        "and the title split holds out shows. All preprocessing was fitted inside each fold. Metrics pool "
        "the out-of-fold predictions in episode units. Bucketed MAE uses the observed drop episode. "
        "Sparse MAE uses viewers with fewer than 10 other TV entries "
        f"({metadata['sparse_rows']:,} rows). Treat the sparse result as a diagnostic given the sample size.",
        "",
        "The feature contract uses score, episode count, release year, normalized genres, viewer "
        "profile buckets, and length fit. It preserves missing source values as NaN before model "
        "preprocessing. Title and user identifiers, viewing status, post-drop progress and catalog "
        "engagement counts are excluded from the model matrix.",
        "",
        "### Unseen users",
        "",
    ]
    _append_metrics_table(lines, results, "user_id")
    lines.extend(["", "### Unseen titles", ""])
    _append_metrics_table(lines, results, "anime_id")
    lines.extend([
        "",
        "### Candidate settings",
        "",
        f"Fixed model seed {SEED}. Ridge uses alpha 10 and fold-local scaling. Random Forest and Extra "
        "Trees use 64 trees, depth 14, minimum leaf size 6 and a 70% feature sample. "
        "All HistGB runs use 140 iterations with early stopping disabled. The untuned runs use learning rate 0.1, "
        "31 maximum leaves, no depth cap, minimum leaf size 20 and L2 of 0. The tuned absolute-error "
        "run uses rate 0.05, 15 leaves, depth 4 and L2 of 1. The tuned squared-error run uses rate 0.06, "
        "31 leaves, depth 6, minimum leaf size 30 and L2 of 0.5.",
        "",
        "## Selected model",
        "",
        f"**{winner}** ranked first on the equally weighted mean of the two overall MAEs "
        f"({_selection_key(results[winner])[0]:.3f} episodes). The runner-up was {ranked[1]} "
        f"({_selection_key(results[ranked[1]])[0]:.3f}). Average 1–3 and 4–12 bucket MAE across both "
        "splits breaks a tie on overall MAE.",
        "",
        f"The winner’s 1–3 and 4–12 MAEs were {results[winner]['user_id']['1–3 MAE']:.3f} and "
        f"{results[winner]['user_id']['4–12 MAE']:.3f} on unseen users, and "
        f"{results[winner]['anime_id']['1–3 MAE']:.3f} and "
        f"{results[winner]['anime_id']['4–12 MAE']:.3f} on unseen titles. "
        f"It was refitted on all {len(y):,} rows and exported to `models/drop_predictor.joblib`.",
        "",
        "Candidate selection and reported performance use the same group folds. "
        "An additional holdout is needed for a selection-independent performance estimate. "
        "The title split evaluates historical metadata for unseen shows. It can share users across folds, "
        "so precomputed viewer profiles can include other drops from held-out titles. "
        "The missing-genre stress check below approximates one live payload gap.",
        "",
        "## Error analysis and sparse inputs",
        "",
        "| Observed drop | Rows | Title-fold median signed error | Title-fold P90 absolute error |",
        "| --- | ---: | ---: | ---: |",
    ])
    title_errors = predictions["anime_id"] - y
    for label, mask in _buckets(y).items():
        signed = title_errors[mask]
        lines.append(
            f"| {label} | {mask.sum():,} | {np.median(signed):+.3f} | {np.quantile(np.abs(signed), .9):.3f} |"
        )
    lines.extend([
        "",
        "Signed error is prediction minus observed episode. Positive values indicate late estimates. "
        "The exported pipeline enforces a minimum of 1 episode.",
        "",
        f"- Masking all genre fields on the title validation folds gave the winner an MAE of "
        f"{metadata['title_cv_missing_genres_mae']:.3f} episodes "
        f"({results[winner]['anime_id']['MAE']:.3f} with the original inputs).",
        f"- Smoke check of the refitted pipeline with default manual profile values gave "
        f"{manual_predictions[0]:.3f} episodes on a populated 12-episode payload and "
        f"{manual_predictions[1]:.3f} with all title metadata missing. "
        "These payloads have no observed outcome.",
        "",
        "## Held-out permutation importance",
        "",
        f"Increase in MAE after shuffling one input at a time in {importance_rows:,} rows sampled "
        "from the first unseen-title fold. Three permutations per input. Related inputs can share "
        "importance, and negative estimates can occur on this sample.",
        "",
        "| Feature | Mean increase in MAE | Standard deviation |",
        "| --- | ---: | ---: |",
    ])
    lines.extend(f"| `{name}` | {mean:+.3f} | {std:.3f} |" for name, mean, std in importances)
    if REPORT_PATH.exists():
        _, heading, section = REPORT_PATH.read_text(encoding="utf-8").partition(ABLATION_SECTION)
        if heading:
            lines.extend(["", heading + section.rstrip()])
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _load_benchmark():
    cohort = json.loads(COHORT_PATH.read_text(encoding="utf-8"))
    if cohort["training_csv_sha256"] != sha256_file(TRAINING_PATH):
        raise ValueError("The training CSV and cohort summary differ. Run python -m src.data.prepare.")
    dataset = pd.read_csv(TRAINING_PATH)
    features = dataset.loc[:, list(FEATURE_COLUMNS)]
    y = dataset[TARGET].to_numpy(dtype=float)
    if not (np.isfinite(y) & (y >= 1) & (y <= features["episode_count"].to_numpy())).all():
        raise ValueError("Training targets must fall within the recorded episode counts.")
    return cohort, dataset, features, y


def _ablation_inputs(features):
    episodes = features["episode_count"]
    slow_start = features["drops_slow_start"]
    return pd.DataFrame({
        "cour_count": np.ceil(episodes / 13),
        "is_long_running": episodes.gt(50).astype(float).where(episodes.notna()),
        "log_episode_count": np.log1p(episodes),
        "genre_count": features[list(GENRE_COLUMNS.values())].sum(axis=1, min_count=1),
        "score_missing_flag": features["score"].isna().astype(float),
        "short_run_slow_start": (episodes.le(13) & slow_start.eq(1)).astype(float).where(
            episodes.notna() & slow_start.notna()
        ),
    }, index=features.index)


def _write_ablation(baseline_hash, results, selected):
    report, _, _ = REPORT_PATH.read_text(encoding="utf-8").partition(ABLATION_SECTION)
    lines = [
        ABLATION_SECTION,
        "",
        "All trials use the original 30,859 rows, their original order, the same five user and five title "
        "folds, and the same absolute-error HistGradientBoosting settings. Each trial adds features to the "
        "existing inputs. The rerun baseline was verified against the saved benchmark before scoring additions.",
        "",
        "- `cour_count` approximates the number of 13-episode blocks. `is_long_running` flags series above "
        "50 episodes. `log_episode_count` represents relative changes in series length.",
        "- `genre_count` counts recognized genre labels and stays missing if none are known. "
        "`score_missing_flag` marks an unavailable score.",
        "- `short_run_slow_start` marks a series of at most 13 episodes paired with a viewer who tends "
        "to drop slow starts. It stays missing if either input is unknown.",
        "",
        f"The keep rule requires at least {MIN_ABLATION_GAIN:.3f} episodes of improvement in mean MAE across the "
        "two splits, with no increase in either split's MAE at full precision. Median AE is reported separately.",
        "",
        "| Feature set | Unseen-user MAE | Unseen-user Median AE | Unseen-title MAE | Unseen-title Median AE | Decision |",
        "| --- | ---: | ---: | ---: | ---: | --- |",
    ]
    for label, scores in results.items():
        values = [
            f"{scores[group][metric]:.4f}" for group in GROUP_COLUMNS for metric in ("MAE", "Median AE")
        ]
        decision = "Kept" if label == selected else "Rejected"
        lines.append(f"| {label} | " + " | ".join(values) + f" | {decision} |")
    lines.extend(["", f"Baseline training CSV SHA-256 `{baseline_hash}`."])
    REPORT_PATH.write_text(report.rstrip() + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")


def run_ablation():
    cohort, dataset, features, y = _load_benchmark()
    baseline = json.loads(METADATA_PATH.read_text(encoding="utf-8"))
    baseline_hash = cohort["training_csv_sha256"]
    if baseline["cohort"]["training_csv_sha256"] != baseline_hash or baseline["winner"] != "HistGB absolute":
        raise ValueError("Feature ablation requires the original benchmark cohort and HistGB absolute model.")
    folds = _group_folds(dataset, features, y)
    sparse = features["user_history_size"].eq("<10").to_numpy()
    extra = _ablation_inputs(features)
    trials = {
        "Current features": (),
        **{f"+ `{name}`": (name,) for name in extra},
        "+ Scheduling pair": ("cour_count", "is_long_running"),
        "+ All six": tuple(extra.columns),
    }
    results = {}
    for label, additions in trials.items():
        trial_features = features.join(extra[list(additions)])
        pipeline = build_pipeline(_absolute_histogram(), numeric_columns=(*MODEL_NUMERIC, *additions))
        scores = {}
        for group, splits in folds.items():
            predictions, _ = _evaluate(pipeline, trial_features, y, splits)
            scores[group] = _metrics(y, predictions, sparse)
        if not additions:
            reference = baseline["winner_cv_metrics"]
            for group in GROUP_COLUMNS:
                for metric in ("MAE", "Median AE"):
                    if not np.isclose(scores[group][metric], reference[group][metric], rtol=0, atol=1e-8):
                        raise ValueError(f"The ablation baseline did not reproduce the saved {group} {metric}.")
        results[label] = scores
        print(f"{label}: user MAE {scores['user_id']['MAE']:.6f}, title MAE {scores['anime_id']['MAE']:.6f}", flush=True)

    control = results["Current features"]
    eligible = [
        label for label in list(results)[1:]
        if all(results[label][group]["MAE"] <= control[group]["MAE"] for group in GROUP_COLUMNS)
        and _selection_key(control)[0] - _selection_key(results[label])[0] >= MIN_ABLATION_GAIN
    ]
    selected = min(eligible, key=lambda label: _selection_key(results[label]), default="Current features")
    _write_ablation(baseline_hash, results, selected)
    print(f"Selected {selected}. Saved {REPORT_PATH.relative_to(ROOT)}.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", action="store_true", help="Compare serving-safe features on the original folds.")
    if parser.parse_args().ablation:
        run_ablation()
        return

    cohort, dataset, features, y = _load_benchmark()
    folds = _group_folds(dataset, features, y)
    sparse = features["user_history_size"].eq("<10").to_numpy()
    missing_genres = features.copy()
    missing_genres.loc[:, list(GENRE_COLUMNS.values())] = np.nan
    experiments = candidates()
    results = {}
    predictions = {}
    title_stress = {}
    for name, pipeline in experiments.items():
        start = perf_counter()
        results[name] = {}
        predictions[name] = {}
        for group, splits in folds.items():
            original, masked = _evaluate(pipeline, features, y, splits, missing_genres if group == "anime_id" else None)
            predictions[name][group] = original
            results[name][group] = _metrics(y, original, sparse)
            if masked is not None:
                title_stress[name] = _mae(np.abs(y - masked))
        print(
            f"{name}: user MAE {results[name]['user_id']['MAE']:.3f}, "
            f"title MAE {results[name]['anime_id']['MAE']:.3f} ({perf_counter() - start:.1f}s)",
            flush=True,
        )

    winner = min(results, key=lambda name: _selection_key(results[name]))
    pipeline = experiments[winner]
    print(f"Refitting {winner} and evaluating held-out feature importance.", flush=True)
    fitted = clone(pipeline).fit(features, y)
    manual_predictions = fitted.predict(pd.DataFrame([
        build_feature_row({"episodes": 12, "year": 2018, "score": 8.1, "genres": ["Action", "Fantasy"]}, MANUAL_PROFILE),
        build_feature_row({}, MANUAL_PROFILE),
    ]))
    if not (np.isfinite(manual_predictions) & (manual_predictions >= 1)).all():
        raise ValueError("The winning pipeline produced invalid manual-profile predictions.")
    importances, importance_rows = _feature_importance(pipeline, features, y, folds["anime_id"][0])
    metadata = {
        "schema_version": 2,
        "scikit_learn_version": sklearn.__version__,
        "model_name": winner,
        "mae": _selection_key(results[winner])[0],
        "median_ae": float(np.mean([scores["Median AE"] for scores in results[winner].values()])),
        "winner": winner,
        "winner_settings": _model_settings(pipeline),
        "feature_columns": FEATURE_COLUMNS,
        "genre_vocabulary": GENRE_VOCABULARY,
        "genre_columns": GENRE_COLUMNS,
        "profile_categories": PROFILE_CATEGORIES,
        "target": TARGET,
        "cohort": cohort,
        "cv": {"splitter": "GroupKFold", "n_splits": N_SPLITS, "group_columns": GROUP_COLUMNS},
        "selection": "Lowest mean overall MAE across both splits, then mean early and mid bucket MAE.",
        "sparse_rows": int(sparse.sum()),
        "winner_cv_metrics": results[winner],
        "cv_metrics": results,
        "title_cv_missing_genres_mae": title_stress[winner],
        "candidates": {name: _model_settings(candidate) for name, candidate in experiments.items()},
    }
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Joblib can load protocol-5 pickles. This path avoids array reshaping
    # deprecated by NumPy 2.5 in Joblib's array-specific unpickler.
    with MODEL_PATH.open("wb") as stream:
        pickle.dump(fitted, stream, protocol=5)
    METADATA_PATH.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    write_report(metadata, y, predictions[winner], importances, importance_rows, manual_predictions)
    for path in (MODEL_PATH, METADATA_PATH, REPORT_PATH):
        print(f"Saved {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
