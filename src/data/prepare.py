"""Build the v2 drop-episode cohort and share its feature contract with serving."""

import hashlib
import json
import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ANIME_SOURCE = ROOT / "data/raw/anime_2020_corrected.csv"
HISTORY_SOURCE = ROOT / "data/raw/animelist.csv"
TRAINING_PATH = ROOT / "data/processed/training_v2.csv"
CLEANED_CATALOG_PATH = ROOT / "data/processed/cleaned_anime.csv"
COHORT_PATH = ROOT / "data/audit/training_v2_cohort.json"
QUARANTINE_PATH = ROOT / "data/audit/training_v2_quarantine.csv"
GROUP_COLUMNS = ("user_id", "anime_id")
TARGET = "target_drop_episode"
DROPPED_STATUS = 4

GENRE_VOCABULARY = (
    "Action", "Adventure", "Comedy", "Drama", "Fantasy", "Horror", "Mystery",
    "Romance", "Sci-Fi", "Slice of Life", "Sports", "Supernatural", "Suspense",
    "Mecha", "Military", "Music", "Psychological", "School", "Historical",
    "Shounen", "Shoujo", "Seinen",
)


def _genre_key(name):
    return re.sub(r"[^a-z0-9]", "", name.casefold())


_GENRE_LOOKUP = {_genre_key(name): name for name in GENRE_VOCABULARY}
_GENRE_LOOKUP.update(sciencefiction="Sci-Fi", thriller="Suspense", shonen="Shounen", shojo="Shoujo")
GENRE_COLUMNS = {name: f"genre_{name.lower().replace(' ', '_').replace('-', '_')}" for name in GENRE_VOCABULARY}
PROFILE_CATEGORIES = {
    "user_history_size": ("<10", "10-50", "50+"),
    "user_completion_rate": ("low", "medium", "high"),
    "user_avr_drop_ep": ("early", "midway", "late"),
    "length_tolerance": ("short", "medium", "long"),
    "status_preference": ("completed", "ongoing"),
}
MODEL_NUMERIC = ("score", "episode_count", "airing_year", "drops_slow_start", "length_fit", *GENRE_COLUMNS.values())
MODEL_CATEGORICAL = tuple(PROFILE_CATEGORIES)
FEATURE_COLUMNS = (*MODEL_NUMERIC, *MODEL_CATEGORICAL)
COHORT_RULES = (
    "Match interaction anime_id to MAL_ID in anime_2020_corrected.csv.",
    "Label TV titles with watching_status == 4, a positive integer episode count, "
    "and an integer watched_episodes between 1 and episode_count inclusive.",
    "Exclude episode-zero drops and quarantine labels above the recorded series length.",
    "Build each profile from the viewer's other TV entries across all statuses. "
    "Only valid positive drops inform drop timing and slow-start behavior.",
    "Keep user_id and anime_id for splits only. Do not use them as model features.",
)


def normalize_genres(genres):
    """Accept comma-separated strings, lists of names, or lists of name objects."""
    if isinstance(genres, str):
        genres = genres.split(",")
    if not isinstance(genres, (list, tuple)):
        return set()
    names = [item.get("name") if isinstance(item, Mapping) else item for item in genres]
    return {
        _GENRE_LOOKUP[key] for name in names if isinstance(name, str)
        if (key := _genre_key(name)) in _GENRE_LOOKUP
    }


def _number(value):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return np.nan
    return parsed if np.isfinite(parsed) else np.nan


def _positive_integer(value):
    number = _number(value)
    return number if number > 0 and number.is_integer() else np.nan


def episode_count(anime_meta):
    """Return the normalized episode count, with NaN for unknown lengths."""
    return _positive_integer(anime_meta.get("episodes", anime_meta.get("episode_count")))


def build_feature_row(anime_meta, user_profile=None):
    """Build the model inputs from catalog or search metadata and a bucketed profile.

    Missing scores, counts, years and unsupported genres are represented by NaN.
    The caller supplies measured values and leaves unavailable fields empty.
    """
    profile = user_profile if user_profile is not None else {}
    score = _number(anime_meta.get("score"))
    episodes = episode_count(anime_meta)
    year = _positive_integer(anime_meta.get("year", anime_meta.get("airing_year")))
    genres = normalize_genres(anime_meta.get("genres"))
    profile_values = {}
    for field, choices in PROFILE_CATEGORIES.items():
        value = profile.get(field)
        value = value.strip().casefold() if isinstance(value, str) else None
        if field == "user_history_size" and value in ("0", "1-9"):
            value = "<10"
        profile_values[field] = value if value in choices else np.nan

    slow_start = _number(profile.get("drops_slow_start"))
    max_length = {"short": 16, "medium": 50, "long": np.inf}.get(profile_values["length_tolerance"], np.nan)
    length_fit = float(episodes <= max_length) if not np.isnan(episodes) and not np.isnan(max_length) else np.nan
    return {
        "score": score if 0 < score <= 10 else np.nan,
        "episode_count": episodes,
        "airing_year": year if 1900 <= year <= 2100 else np.nan,
        "drops_slow_start": slow_start if slow_start in (0, 1) else np.nan,
        "length_fit": length_fit,
        **{column: float(name in genres) if genres else np.nan for name, column in GENRE_COLUMNS.items()},
        **profile_values,
    }


_PROFILE_SUMS = ("entries", "completed", "known_airing", "ongoing", "valid_drops", "drop_sum", "early_drops")


def _history_contributions(history):
    status = pd.to_numeric(history["watching_status"], errors="coerce")
    watched = pd.to_numeric(history["watched_episodes"], errors="coerce")
    episode_count = pd.to_numeric(history.get("episode_count", np.nan), errors="coerce")
    valid_progress = watched.gt(0) & watched.mod(1).eq(0) & (pd.isna(episode_count) | watched.le(episode_count))
    valid_drop = status.eq(DROPPED_STATUS) & valid_progress
    airing = history["airing_status"]
    return pd.DataFrame({
        "entries": 1,
        "completed": status.eq(2),
        "known_airing": airing.isin(["ongoing", "completed"]),
        "ongoing": airing.eq("ongoing").fillna(False),
        "valid_drops": valid_drop,
        "drop_sum": watched.where(valid_drop, 0),
        "early_drops": valid_drop & watched.le(3),
        "max_progress": watched.where(status.isin([1, 2]) & valid_progress),
    }, index=history.index)


def _bucket_profiles(stats):
    entries = stats["entries"].replace(0, np.nan)
    drop_count = stats["valid_drops"].replace(0, np.nan)
    completion = stats["completed"] / entries
    mean_drop = stats["drop_sum"] / drop_count
    early_fraction = stats["early_drops"] / drop_count
    max_progress = stats["max_progress"]
    ongoing_fraction = stats["ongoing"] / stats["known_airing"].replace(0, np.nan)
    return pd.DataFrame({
        "user_history_size": np.select([entries.gt(50), entries.ge(10)], ["50+", "10-50"], default="<10"),
        "user_completion_rate": pd.Series(
            np.select([completion.gt(0.7), completion.gt(0.3)], ["high", "medium"], default="low"),
            index=stats.index,
        ).where(completion.notna()),
        "user_avr_drop_ep": pd.Series(
            np.select([mean_drop.gt(13), mean_drop.gt(3)], ["late", "midway"], default="early"),
            index=stats.index,
        ).where(mean_drop.notna()),
        "drops_slow_start": early_fraction.gt(0.3).astype(float).where(early_fraction.notna()),
        "length_tolerance": pd.Series(
            np.select([max_progress.gt(50), max_progress.gt(16)], ["long", "medium"], default="short"),
            index=stats.index,
        ).where(max_progress.notna()),
        "status_preference": pd.Series(
            np.where(ongoing_fraction.gt(0.2), "ongoing", "completed"),
            index=stats.index,
        ).where(ongoing_fraction.notna()),
    }, index=stats.index)


def build_user_profile(history, target_anime_id=None):
    """Bucket one viewer's normalized TV list, excluding the requested title if supplied.

    History columns are watching_status, watched_episodes, airing_status (ongoing,
    completed or missing) and optionally episode_count. Supply anime_id when
    passing target_anime_id. The caller filters to TV and maps provider status codes.
    """
    if target_anime_id is not None:
        history = history.loc[history["anime_id"].ne(target_anime_id)]
    contributions = _history_contributions(history)
    stats = contributions[list(_PROFILE_SUMS)].sum().to_frame().T
    stats["max_progress"] = contributions["max_progress"].max()
    return _bucket_profiles(stats).iloc[0].to_dict()


def leave_one_out_profiles(history, target_index):
    """Subtract each dropped interaction from every additive profile statistic."""
    targets = history.loc[target_index]
    if not targets["watching_status"].eq(DROPPED_STATUS).all():
        raise ValueError("Leave-one-out targets must be dropped interactions.")
    contributions = _history_contributions(history)
    by_user = contributions.groupby(history["user_id"], sort=False)
    own_totals = by_user[list(_PROFILE_SUMS)].sum().reindex(targets["user_id"]).set_axis(targets.index)
    stats = own_totals - contributions.loc[targets.index, list(_PROFILE_SUMS)].astype(float)
    # Dropped interactions never contribute to max_progress.
    stats["max_progress"] = targets["user_id"].map(by_user["max_progress"].max())
    return _bucket_profiles(stats)


def _load_catalog():
    catalog = pd.read_csv(ANIME_SOURCE, usecols=["MAL_ID", "Type", "Episodes", "Score", "Genres", "Aired", "Premiered"])
    catalog = catalog.rename(columns={
        "MAL_ID": "anime_id", "Type": "type", "Episodes": "episode_count", "Score": "score", "Genres": "genres",
    })
    catalog["episode_count"] = catalog["episode_count"].map(_positive_integer)
    year_pattern = r"\b((?:19|20)\d{2})\b"
    airing = catalog["Aired"].str.strip()
    started_year = airing.str.extract(year_pattern, expand=False)
    season_year = catalog["Premiered"].str.extract(year_pattern, expand=False)
    catalog["year"] = pd.to_numeric(started_year.fillna(season_year), errors="coerce")
    catalog["airing_status"] = pd.Series("completed", index=catalog.index).where(started_year.notna())
    catalog.loc[started_year.notna() & airing.str.endswith(" to ?", na=False), "airing_status"] = "ongoing"
    return catalog.drop(columns=["Aired", "Premiered"])


def build_search_catalog(source):
    """Rebuild the offline search catalog using its original filters and schema."""
    catalog = pd.read_csv(source).rename(columns={
        "MAL_ID": "anime_id", "Name": "name", "Score": "score", "Genres": "genres",
        "Type": "type", "Episodes": "episodes", "Members": "members",
        "Completed": "completed", "Dropped": "dropped", "Rating": "rating",
    }).drop_duplicates("anime_id")

    catalog["score"] = pd.to_numeric(catalog["score"], errors="coerce")
    catalog["episodes"] = pd.to_numeric(catalog["episodes"], errors="coerce").fillna(1).astype(int)
    for column in ("members", "completed", "dropped"):
        catalog[column] = pd.to_numeric(catalog[column], errors="coerce").fillna(0).astype(int)

    # Archive search also includes multi-episode specials and web releases.
    catalog = catalog.loc[~catalog["type"].isin(["Movie", "OVA"]) & catalog["episodes"].gt(1)].copy()
    for column in ("genres", "type"):
        catalog[column] = catalog[column].fillna("Unknown")
    catalog["rating"] = catalog["rating"].fillna("Unknown").str.split(" - ", n=1).str[0].str.strip()

    airing = catalog["Aired"]
    catalog["airing_status"] = np.where(airing.str.contains("?", regex=False, na=False), "ongoing", "completed")
    catalog["release_year"] = pd.to_numeric(airing.str.extract(r"\b((?:19|20)\d{2})\b", expand=False))

    primary_studios = catalog["Studios"].fillna("Unknown").str.split(",", n=1).str[0].str.strip()
    top_studios = primary_studios.value_counts().head(20).index
    catalog["studio"] = primary_studios.where(primary_studios.isin(top_studios) | primary_studios.eq("Unknown"), "Other")

    return catalog[[
        "anime_id", "name", "score", "genres", "type", "episodes",
        "members", "completed", "dropped", "release_year", "studio", "rating",
        "Duration", "Source", "Favorites", "Plan to Watch", "Premiered", "Aired", "airing_status",
        *[f"Score-{rating}" for rating in range(10, 0, -1)],
    ]]


def prepare_dataset():
    catalog = _load_catalog()
    interactions = pd.read_csv(HISTORY_SOURCE, usecols=[*GROUP_COLUMNS, "watching_status", "watched_episodes"])
    if interactions.duplicated(list(GROUP_COLUMNS)).any():
        raise ValueError("Multiple rows for the same user and title would invalidate leave-one-out profiles.")
    joined = interactions.merge(catalog, on="anime_id", how="left", validate="many_to_one", indicator=True)
    dropped = joined["watching_status"].eq(DROPPED_STATUS)
    matched = joined["_merge"].eq("both")
    tv_history = joined.loc[matched & joined["type"].eq("TV")]
    tv_drops = tv_history.loc[tv_history["watching_status"].eq(DROPPED_STATUS)]
    watched = tv_drops["watched_episodes"]
    episodes = tv_drops["episode_count"]
    zero = watched.eq(0)
    invalid_watch = ~zero & ~(watched.gt(0) & watched.mod(1).eq(0))
    missing_count = ~(zero | invalid_watch) & episodes.isna()
    above_length = ~(zero | invalid_watch | missing_count) & watched.gt(episodes)
    retained = tv_drops.loc[~(zero | invalid_watch | missing_count | above_length)]
    quarantine = tv_drops.loc[above_length, [*GROUP_COLUMNS, "watched_episodes", "episode_count"]].copy()
    quarantine["reason"] = "watched_episodes_above_episode_count"

    profiles = leave_one_out_profiles(tv_history, retained.index)
    title_meta = retained[["score", "episode_count", "year", "genres"]].rename(columns={"episode_count": "episodes"})
    features = pd.DataFrame.from_records(
        (build_feature_row(meta, profile) for meta, profile in zip(
            title_meta.to_dict("records"), profiles.to_dict("records"), strict=True,
        )),
        index=retained.index,
        columns=FEATURE_COLUMNS,
    )
    dataset = retained[list(GROUP_COLUMNS)].join(features)
    dataset[TARGET] = retained["watched_episodes"].astype(int)
    counts = {
        "raw_catalog_titles": len(catalog),
        "raw_catalog_tv_titles": int(catalog["type"].eq("TV").sum()),
        "raw_interactions": len(interactions),
        "raw_dropped_interactions": int(dropped.sum()),
        "excluded_unmatched_title_drops": int((dropped & ~matched).sum()),
        "excluded_non_tv_drops": int((dropped & matched).sum()) - len(tv_drops),
        "tv_history_entries": len(tv_history),
        "tv_drops_before_label_filters": len(tv_drops),
        "excluded_episode_zero": int(zero.sum()),
        "excluded_invalid_watched_episodes": int(invalid_watch.sum()),
        "excluded_missing_or_invalid_episode_count": int(missing_count.sum()),
        "quarantined_above_episode_count": len(quarantine),
        "training_rows": len(dataset),
        "training_users": int(dataset["user_id"].nunique()),
        "training_titles": int(dataset["anime_id"].nunique()),
    }
    return dataset, quarantine, counts


def sha256_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    dataset, quarantine, counts = prepare_dataset()
    search_catalog = build_search_catalog(ANIME_SOURCE)
    TRAINING_PATH.parent.mkdir(parents=True, exist_ok=True)
    COHORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(TRAINING_PATH, index=False)
    search_catalog.to_csv(CLEANED_CATALOG_PATH, index=False)
    quarantine.to_csv(QUARANTINE_PATH, index=False)
    cohort = {
        "counts": counts,
        "rules": COHORT_RULES,
        "sources": {
            path.relative_to(ROOT).as_posix(): sha256_file(path) for path in (ANIME_SOURCE, HISTORY_SOURCE)
        },
        "training_csv_sha256": sha256_file(TRAINING_PATH),
    }
    COHORT_PATH.write_text(json.dumps(cohort, indent=2) + "\n", encoding="utf-8")
    for name, count in counts.items():
        print(f"{name}: {count:,}")
    print(f"Schema: {len(FEATURE_COLUMNS)} model features, {len(GROUP_COLUMNS)} split keys, 1 target.")
    print(f"Columns: {', '.join(dataset.columns)}")
    print(f"Training file: {TRAINING_PATH.relative_to(ROOT)}")
    print(f"Search catalog: {CLEANED_CATALOG_PATH.relative_to(ROOT)} ({len(search_catalog):,} titles)")
    print(f"Quarantine file: {QUARANTINE_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
