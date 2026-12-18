"""Inference for the deployed drop-episode pipeline."""

import json
import logging
from functools import cache
from math import ceil, floor, isfinite
from threading import Lock
from unicodedata import normalize

import joblib
import numpy as np
import pandas as pd

from src.data.prepare import FEATURE_COLUMNS, GENRE_COLUMNS, ROOT, TARGET, TRAINING_PATH, build_feature_row


MODEL_METRIC_FIELDS = ("model_name", "mae", "median_ae")
LENGTH_LIMITS = (13, 26, 60)
MIN_TITLE_VIEWERS = 15
LONG_SERIES_LENGTH = 100
_LFS_POINTER_HEADER = b"version https://git-lfs.github.com/spec/v1"
LOGGER = logging.getLogger(__name__)
_HISTORY_LOCK = Lock()


@cache
def get_model_metadata() -> dict:
    return json.loads((ROOT / "models/metadata.json").read_text(encoding="utf-8"))


@cache
def _load_pipeline():
    with (ROOT / "models/drop_predictor.joblib").open("rb") as model_file:
        if model_file.read(len(_LFS_POINTER_HEADER)) == _LFS_POINTER_HEADER:
            raise RuntimeError(
                "models/drop_predictor.joblib is an unpulled Git LFS pointer. "
                "Run 'git lfs pull' in the original checkout, download a newer copy with the model included, "
                "or rebuild it with 'python -m src.data.prepare' followed by 'python -m src.models.train'."
            )
        model_file.seek(0)
        pipeline = joblib.load(model_file)
    columns = tuple(get_model_metadata()["feature_columns"])
    if columns != FEATURE_COLUMNS or tuple(pipeline.feature_names_in_) != columns:
        raise ValueError("The deployed model, metadata, and feature builder use different schemas.")
    return pipeline


def _title_key(title):
    if not isinstance(title, str):
        return ""
    return "".join(char for char in normalize("NFKC", title).casefold() if char.isalnum())


@cache
def _load_drop_history():
    try:
        history = pd.read_csv(TRAINING_PATH, usecols=["user_id", "anime_id", "episode_count", TARGET])
    except (OSError, ValueError):
        LOGGER.warning("Historical drop data is unavailable at %s", TRAINING_PATH, exc_info=True)
        return {}, {}, {}, np.array([])

    history = history.dropna()
    history = history[history[TARGET].between(1, history["episode_count"])]
    by_id = {
        int(anime_id): np.sort(entries[TARGET].to_numpy())
        for anime_id, entries in history.drop_duplicates(["anime_id", "user_id"]).groupby("anime_id")
        if len(entries) >= MIN_TITLE_VIEWERS
    }
    # The training file has no names. Use the catalog only for unambiguous title-to-ID lookups.
    try:
        catalog = pd.read_csv(ROOT / "data/processed/cleaned_anime.csv", usecols=["anime_id", "name"])
        catalog["key"] = catalog["name"].map(_title_key)
        catalog = catalog[catalog["key"] != ""].drop_duplicates("key", keep=False)
        by_title = {
            row.key: by_id[row.anime_id] for row in catalog.itertuples(index=False) if row.anime_id in by_id
        }
    except (OSError, ValueError):
        by_title = {}

    # Count each viewer once per cohort. A fixed shuffle selects one of their observed drops.
    shuffled = history.assign(cohort=np.searchsorted(LENGTH_LIMITS, history["episode_count"])).sample(
        frac=1, random_state=0
    )
    by_length = {
        cohort: np.sort(entries[TARGET].to_numpy())
        for cohort, entries in shuffled.drop_duplicates(["cohort", "user_id"]).groupby("cohort")
    }
    all_lengths = np.sort(shuffled.drop_duplicates("user_id")[TARGET].to_numpy())
    return by_id, by_title, by_length, all_lengths


def _episode_bins(samples, episode, total):
    user_episode = floor(episode + 0.5)
    chart_end = int(total) if isfinite(total) else max(user_episode, int(samples[-1]))
    # Use the 95th percentile for the main range on long shows and group the rest in a tail bin.
    main_end = chart_end
    if chart_end >= LONG_SERIES_LENGTH:
        main_end = min(chart_end, max(9, ceil(np.percentile(samples, 95))))
    count = min(main_end, 9 if main_end < chart_end else 10)
    edges = [1 + index * main_end // count for index in range(count + 1)]
    if main_end < chart_end:
        edges.append(chart_end + 1)

    bins = []
    for start, stop in zip(edges, edges[1:]):
        end = stop - 1
        frequency = samples.searchsorted(stop) - samples.searchsorted(start)
        bins.append({
            "label": str(start) if start == end else f"{start}–{end}",
            "start": start,
            "end": end,
            "pct": round(100 * int(frequency) / len(samples), 2),
            "is_user_bin": start <= user_episode <= end,
        })
    return bins


def _drop_distribution(anime_meta, episode, total):
    with _HISTORY_LOCK:
        by_id, by_title, by_length, all_lengths = _load_drop_history()
    anime_id = anime_meta.get("anime_id")
    if anime_id is None and anime_meta.get("kitsu_id") is None:
        anime_id = anime_meta.get("mal_id")
    try:
        identifier = float(anime_id)
    except (TypeError, ValueError, OverflowError):
        identifier = 0.0
    samples = (by_id.get(int(identifier)) if identifier > 0 and identifier.is_integer()
               else by_title.get(_title_key(anime_meta.get("title"))))
    source = "Historical drops for this title"
    if samples is None:
        cohort = np.searchsorted(LENGTH_LIMITS, total) if isfinite(total) else None
        samples = by_length.get(cohort)
        source = "Similar-length series cohort"
    if samples is None:
        samples = all_lengths
        source = "All-length historical cohort"
    if not len(samples):
        return None

    size = len(samples)
    return {
        "source_label": f"{source} ({size} viewers)",
        "sample_size": size,
        "crowd_median": float(np.median(samples)),
        "user_percentile": round(100 * int(samples.searchsorted(episode, side="right")) / size),
        "bins": _episode_bins(samples, episode, total),
    }


def _drop_reasons(row):
    total = row["episode_count"]
    tolerance = row["length_tolerance"]
    if not isfinite(total):
        length = "The episode count is unavailable for this title."
    elif isinstance(tolerance, str):
        fit = "fits" if row["length_fit"] == 1 else "exceeds"
        length = f"The series length ({total:g} episodes) {fit} the profile's {tolerance} length preference."
    else:
        length = f"The series has {total:g} episodes. The profile has no length preference."

    profile = []
    completion = row["user_completion_rate"]
    if isinstance(completion, str):
        profile.append(f"{'moderate' if completion == 'medium' else completion} completion")
    timing = {"early": "early drops", "midway": "mid-season drops", "late": "late drops"}.get(row["user_avr_drop_ep"])
    if timing:
        profile.append(timing)
    if isfinite(row["drops_slow_start"]):
        profile.append("a tendency to drop slow starts" if row["drops_slow_start"] else "tolerance for slow starts")
    reasons = [length, "The viewer profile indicates " + ", ".join(profile) + "." if profile
               else "Completion, drop timing, and slow-start preferences are unavailable."]

    score = row["score"]
    if isfinite(score):
        rating = "high " if score >= 8 else "lower " if score < 7 else ""
        reasons.append(f"The title has a {rating}catalog score of {score:g}/10.")
    elif isfinite(row["airing_year"]):
        reasons.append(f"The title first aired in {row['airing_year']:g}.")
    else:
        genres = [name for name, feature in GENRE_COLUMNS.items() if row[feature] == 1][:3]
        if genres:
            reasons.append("Catalog genres include " + ", ".join(genres) + ".")
    return reasons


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
        "drop_distribution": _drop_distribution(anime_meta, episode, total),
        "drop_reasons": _drop_reasons(row),
    }
