"""Inference for the deployed drop-episode pipeline."""

import json
from functools import cache
from math import isfinite

import joblib
import pandas as pd

from src.data.prepare import FEATURE_COLUMNS, ROOT, build_feature_row


MODEL_METRIC_FIELDS = ("model_name", "mae", "median_ae")


@cache
def get_model_metadata() -> dict:
    return json.loads((ROOT / "models/metadata.json").read_text(encoding="utf-8"))


@cache
def _load_pipeline():
    columns = tuple(get_model_metadata()["feature_columns"])
    pipeline = joblib.load(ROOT / "models/drop_predictor.joblib")
    if columns != FEATURE_COLUMNS or tuple(pipeline.feature_names_in_) != columns:
        raise ValueError("The deployed model, metadata, and feature builder use different schemas.")
    return pipeline


def predict_drop_episode(anime_meta: dict, user_profile: dict) -> dict:
    row = build_feature_row(anime_meta, user_profile)
    features = pd.DataFrame([row], columns=FEATURE_COLUMNS)
    prediction = float(_load_pipeline().predict(features)[0])
    if not isfinite(prediction):
        raise ValueError("The drop predictor returned a non-finite episode.")

    total = row["episode_count"]
    prediction = max(1.0, prediction)
    if isfinite(total):
        prediction = min(prediction, total)
    episode = round(prediction, 1)
    if episode <= 3:
        bucket = "1-3"
    elif episode <= 12:
        bucket = "4-12"
    else:
        bucket = "13+"

    metadata = get_model_metadata()
    return {
        "predicted_drop_episode": episode,
        "drop_bucket": bucket,
        "model_metrics": {key: metadata[key] for key in MODEL_METRIC_FIELDS},
    }
