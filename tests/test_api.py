import json
from math import isfinite
from unittest.mock import patch

import pytest
from requests.exceptions import ConnectionError, Timeout

from api import MALProfileError, MODERN_ANIME_INDEX, POPULAR_POSTERS, app
from src.data.prepare import ROOT
from src.models.predict import predict_drop_episode


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    with app.test_client() as client:
        yield client


def test_health(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.get_json() == {"status": "healthy"}


def test_home_serves_index(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.mimetype == "text/html"
    assert response.data == (ROOT / "web/index.html").read_bytes()


def test_model_info(client):
    response = client.get("/model_info")

    assert response.status_code == 200
    metadata = response.get_json()
    assert metadata == json.loads((ROOT / "models/metadata.json").read_text(encoding="utf-8"))
    for metric in ("mae", "median_ae"):
        assert isfinite(metadata[metric])


def test_search_anime(client):
    with patch("api.requests.get", side_effect=ConnectionError):
        response = client.get("/search_anime", query_string={"q": "Death Note"})

    assert response.status_code == 200
    results = response.get_json()["data"]
    assert isinstance(results, list)
    assert results


@pytest.mark.parametrize(
    "genres",
    [
        [{"name": "Mystery"}, {"name": "Supernatural"}],
        ["Mystery", "Supernatural"],
        "Mystery, Supernatural",
    ],
    ids=["objects", "names", "comma-separated"],
)
def test_predict_user_anime(client, genres):
    with patch("api.predict_drop_episode", wraps=predict_drop_episode) as predict:
        response = client.post(
            "/predict_user_anime",
            json={
                "anime_data": {
                    "mal_id": 1535,
                    "score": 8.63,
                    "episodes": 37,
                    "members": 2589552,
                    "year": 2006,
                    "genres": genres,
                },
                "custom_user_features": {
                    "user_history_size": "10-50",
                    "user_completion_rate": "medium",
                    "user_avr_drop_ep": "midway",
                    "drops_slow_start": 1,
                    "length_tolerance": "long",
                    "status_preference": "completed",
                },
            },
        )

    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["profile_source"] == "Manual Configuration"
    assert body["profile_fallback"] is False
    assert body["profile_warning"] is None
    episode = body["predicted_drop_episode"]
    assert type(episode) in (int, float)
    assert isfinite(episode)
    assert 1 <= episode <= 37
    assert body["drop_bucket"] in {"1-3", "4-12", "13+"}
    metadata = client.get("/model_info").get_json()
    assert body["model_metrics"] == {key: metadata[key] for key in ("model_name", "mae", "median_ae")}
    predict.assert_called_once()
    assert predict.call_args.args[0]["genres"] == ["Mystery", "Supernatural"]


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (MALProfileError("The MyAnimeList anime list is empty or private."), "empty or private"),
        (Timeout(), "timed out"),
        (ConnectionError(), "could not be loaded"),
    ],
)
def test_predict_user_anime_falls_back_when_mal_lookup_fails(client, error, reason):
    with patch("api.compute_user_features", side_effect=error) as lookup:
        response = client.post(
            "/predict_user_anime",
            json={"anime_data": {"mal_id": 1535, "episodes": 37}, "mal_username": "viewer"},
        )

    lookup.assert_called_once_with("viewer", target_anime_id=1535)
    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["profile_source"] == "Baseline Profile (Public List Unavailable)"
    assert body["profile_fallback"] is True
    assert reason in body["profile_warning"]
    assert "baseline profile" in body["profile_warning"]


@pytest.mark.parametrize(
    ("status", "reason"),
    [(403, "public"), (404, "find that profile"), (200, "empty or private")],
)
def test_mal_lookup_maps_unavailable_lists_to_warnings(client, status, reason):
    with patch("api.requests.get") as get:
        get.return_value.status_code = status
        get.return_value.json.return_value = []
        response = client.post("/predict_user_anime", json={"anime_data": {}, "mal_username": "viewer"})

    assert response.status_code == 200
    assert response.json["profile_fallback"] is True
    assert reason in response.json["profile_warning"]


def test_public_mal_profile_uses_shared_features_without_target_or_non_tv_entries(client):
    def entry(anime_id, status, watched, media_type):
        return {
            "anime_id": anime_id,
            "status": status,
            "num_watched_episodes": watched,
            "anime_media_type_string": media_type,
            "anime_num_episodes": 24,
            "anime_airing_status": 2,
        }

    with patch("api.requests.get") as get:
        get.return_value.status_code = 200
        get.return_value.json.return_value = [
            entry(1535, 4, 1, "TV"),
            entry(40000, 4, 10, "TV"),
            entry(40001, 4, 1, "Movie"),
        ]
        response = client.post("/predict_user_anime", json={
            "anime_data": {"mal_id": 1535, "episodes": 37},
            "mal_username": "viewer",
        })

    assert response.status_code == 200, response.get_json()
    body = response.get_json()
    assert body["profile_fallback"] is False
    assert body["profile_warning"] is None
    assert body["user_features"]["user_avr_drop_ep"] == "midway"
    assert body["user_features"]["drops_slow_start"] == 0
    assert body["user_features"]["length_tolerance"] is None


def test_modern_index_reuses_mal_cdn_posters():
    matches = [entry for entry in MODERN_ANIME_INDEX
               if POPULAR_POSTERS.get(entry["mal_id"], "").startswith("https://cdn.myanimelist.net/")]
    assert matches
    for entry in matches:
        assert set(entry["images"]["jpg"].values()) == {POPULAR_POSTERS[entry["mal_id"]]}


def test_proxy_image_removed(client):
    assert client.get("/proxy_image").status_code == 404
