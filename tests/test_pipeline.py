from unittest.mock import patch

import joblib
import numpy as np
import pandas as pd
import pytest

from src.data.prepare import (
    FEATURE_COLUMNS, GROUP_COLUMNS, ROOT, TARGET, TRAINING_PATH,
    build_feature_row, build_user_profile, leave_one_out_profiles,
)
from src.models.predict import predict_drop_episode


def test_training_targets_are_within_series_bounds():
    dataset = pd.read_csv(TRAINING_PATH, usecols=[TARGET, "episode_count"])

    assert not dataset.empty
    assert dataset.notna().all().all()
    assert (dataset[TARGET] >= 1).all()
    assert (dataset[TARGET] <= dataset["episode_count"]).all()


def test_leave_one_out_profile_excludes_the_target_interaction():
    history = pd.DataFrame({
        "user_id": [1] * 10,
        "anime_id": list(range(10)),
        "watching_status": [4, 4, *([2] * 8)],
        "watched_episodes": [2, 9, *([22] * 8)],
        "episode_count": [24] * 10,
        "airing_status": ["ongoing", "completed", "completed", "completed", *([None] * 6)],
    })
    profile = leave_one_out_profiles(history, [0])
    history.loc[0, "watched_episodes"] = 24
    pd.testing.assert_frame_equal(profile, leave_one_out_profiles(history, [0]))

    assert profile.loc[0].to_dict() == {
        "user_history_size": "<10",
        "user_completion_rate": "high",
        "user_avr_drop_ep": "midway",
        "drops_slow_start": 0.0,
        "length_tolerance": "medium",
        "status_preference": "completed",
    }
    assert build_user_profile(history, target_anime_id=0) == profile.loc[0].to_dict()


def test_feature_row_normalizes_provider_genres_and_preserves_missing_scores():
    raw = {"score": 0, "genres": "Science Fiction, mystery"}
    search = {"score": None, "genres": [{"name": "Sci-Fi"}, {"name": "Mystery"}]}
    rows = pd.DataFrame([build_feature_row(raw), build_feature_row(search)])

    assert rows["score"].isna().all()
    assert rows["genre_sci_fi"].eq(1).all()
    assert rows["genre_mystery"].eq(1).all()
    pd.testing.assert_series_equal(rows.iloc[0], rows.iloc[1], check_names=False)


def test_exported_pipeline_accepts_full_and_sparse_payloads(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    pipeline = joblib.load(ROOT / "models/drop_predictor.joblib")
    complete = build_feature_row(
        {"score": 8.63, "episodes": 37, "year": 2006, "genres": [{"name": "Mystery"}, {"name": "Supernatural"}]},
        {
            "user_history_size": "10-50",
            "user_completion_rate": "medium",
            "user_avr_drop_ep": "midway",
            "drops_slow_start": 0,
            "length_tolerance": "long",
            "status_preference": "completed",
        },
    )
    payloads = pd.DataFrame([complete, build_feature_row({}, {"user_history_size": "<10"})])
    predictions = pipeline.predict(payloads)

    assert list(pipeline.feature_names_in_) == list(FEATURE_COLUMNS)
    assert set(GROUP_COLUMNS).isdisjoint(pipeline.feature_names_in_)
    assert predictions.shape == (2,)
    assert np.isfinite(predictions).all()
    assert (predictions >= 1).all()


@pytest.mark.parametrize(
    ("meta", "raw", "episode", "bucket"),
    [
        ({"episode_count": 2}, 8.27, 2.0, "1-3"),
        ({}, -1.0, 1.0, "1-3"),
        ({"episodes": 0}, 8.27, 8.3, "4-12"),
        ({"episodes": 20}, 15.43, 15.4, "13+"),
    ],
)
def test_predictor_clips_and_buckets_episodes(meta, raw, episode, bucket):
    with patch("src.models.predict._load_pipeline") as load:
        load.return_value.predict.return_value = [raw]
        result = predict_drop_episode(meta, {})

    assert result["predicted_drop_episode"] == episode
    assert result["drop_bucket"] == bucket
