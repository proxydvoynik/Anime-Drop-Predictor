import json
from math import isfinite
from unittest.mock import Mock, call, patch

import pytest
from requests.exceptions import ConnectionError, HTTPError, Timeout

from api import MALProfileError, MODERN_ANIME_INDEX, app
from src.data.prepare import ROOT
from src.models.predict import predict_drop_episode


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    with app.test_client() as client:
        yield client


@pytest.fixture
def details_providers(monkeypatch):
    monkeypatch.setattr("api._DETAILS_CACHE", {})
    monkeypatch.setattr("api._EPISODE_CACHE", {})
    with patch("api.requests.post") as post, patch("api.requests.get") as get:
        yield post, get


def provider_response(data=None, status=200):
    response = Mock(status_code=status)
    response.json.return_value = {"data": data}
    if status >= 400:
        response.raise_for_status.side_effect = HTTPError(response=response)
    return response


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
    death_note = next(result for result in results if result["mal_id"] == 1535)
    assert death_note["images"]["jpg"]["image_url"] == "https://cdn.myanimelist.net/images/anime/9/9453l.jpg"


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
    distribution = body["drop_distribution"]
    assert distribution["source_label"].startswith("Historical drops for this title")
    assert distribution["sample_size"] >= 15
    assert 1 <= distribution["crowd_median"] <= 37
    assert 0 <= distribution["user_percentile"] <= 100
    assert 8 <= len(distribution["bins"]) <= 12
    assert sum(bin["is_user_bin"] for bin in distribution["bins"]) == 1
    assert 2 <= len(body["drop_reasons"]) <= 3
    assert all(isinstance(reason, str) and reason.strip() for reason in body["drop_reasons"])
    metadata = client.get("/model_info").get_json()
    assert body["model_metrics"] == {key: metadata[key] for key in ("model_name", "mae", "median_ae")}
    predict.assert_called_once()
    assert predict.call_args.args[0]["genres"] == ["Mystery", "Supernatural"]


def test_unknown_title_uses_length_cohort(client):
    response = client.post("/predict_user_anime", json={
        "anime_data": {"title": "Unseen Test Series", "kitsu_id": 1535, "mal_id": 1535, "episodes": 24},
    })

    assert response.status_code == 200
    history = response.json["drop_distribution"]
    assert history["source_label"].startswith("Similar-length series cohort")
    assert history["sample_size"] > 15
    assert history["bins"][0]["start"] == 1
    assert history["bins"][-1]["end"] == 24
    assert sum(bin["is_user_bin"] for bin in history["bins"]) == 1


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


def test_modern_index_embeds_known_poster_urls():
    posters = {entry["mal_id"]: entry["images"]["jpg"]["image_url"] for entry in MODERN_ANIME_INDEX}

    assert posters[44511] == "https://cdn.myanimelist.net/images/anime/1806/126216l.jpg"
    assert all(url.startswith("https://") for url in posters.values())


def test_proxy_image_removed(client):
    assert client.get("/proxy_image").status_code == 404


def test_anime_details_maps_media_and_caches_mal_lookup(client, details_providers):
    post, get = details_providers
    cast = [
        {"role": "SUPPORTING", "node": {"name": {"full": "Supporting character"}}},
        {
            "role": "MAIN",
            "node": {"name": {"full": "Lead character"}, "image": {"large": "https://example.test/lead.jpg"}},
            "voiceActors": [{"name": {"full": "Japanese actor"}}],
        },
        *({"role": "MAIN", "node": {"name": {"full": f"Lead {i}"}}} for i in range(5)),
    ]
    post.return_value = provider_response({"Media": {
        "id": 1535,
        "idMal": 1535,
        "description": "<p>Anime <i>synopsis</i> &amp; context.</p><p>More details.</p>",
        "studios": {"nodes": [{"name": "Studio"}, None]},
        "source": "LIGHT_NOVEL",
        "season": "FALL",
        "seasonYear": 2006,
        "duration": 23,
        "averageScore": 86,
        "popularity": 2,
        "genres": ["Thriller"],
        "tags": [
            {"name": "Lowest priority", "rank": 10, "isMediaSpoiler": False},
            {"name": "Hidden twist", "rank": 100, "isMediaSpoiler": True},
            {"name": "Detective", "rank": 90, "isMediaSpoiler": False},
            {"name": "Crime", "rank": 93, "isMediaSpoiler": False},
            {"name": "Urban", "rank": 15, "isMediaSpoiler": False},
        ],
        "characters": {"edges": cast},
    }})

    response = client.get("/anime_details?mal_id=1535&title=Death+Note")
    assert response.status_code == 200
    body = response.json
    assert body["mal_id"] == 1535
    assert body["synopsis"] == "Anime synopsis & context.\nMore details."
    assert body["background"] == "Crime, Detective, Urban"
    assert body["facts"] == {
        "studios": ["Studio"], "source": "Light Novel", "season": "fall", "year": 2006,
        "duration": "23 min per ep", "rating": "86/100", "rank": None, "popularity": 2,
        "demographics": [], "themes": ["Thriller"],
    }
    assert len(body["characters"]) == 6
    assert all(character["role"] == "Main" for character in body["characters"])
    assert body["characters"][0] == {
        "name": "Lead character", "role": "Main",
        "image_url": "https://example.test/lead.jpg", "voice_actor": "Japanese actor",
    }
    assert client.get("/anime_details?mal_id=1535").json == body
    post.assert_called_once()
    url, = post.call_args.args
    assert url == "https://graphql.anilist.co"
    assert post.call_args.kwargs["timeout"] == 6
    query = post.call_args.kwargs["json"]
    assert query["variables"] == {"malId": 1535}
    assert "Media(idMal: $malId, search: $title, type: ANIME)" in query["query"]
    assert "voiceActors(language: JAPANESE)" in query["query"]
    get.assert_not_called()


@pytest.mark.parametrize("mal_id", [None, "invalid", "9999999"])
def test_anime_details_resolves_title_when_mal_id_is_unusable(client, details_providers, mal_id):
    post, _ = details_providers
    post.return_value = provider_response({"Media": {"idMal": 1535, "description": "Overview"}})
    if mal_id == "9999999":
        post.side_effect = [provider_response({"Media": None}), post.return_value]
    params = {"title": "Death Note"}
    if mal_id is not None:
        params["mal_id"] = mal_id

    response = client.get("/anime_details", query_string=params)
    assert response.status_code == 200
    assert response.json["mal_id"] == 1535
    assert response.json["synopsis"] == "Overview"
    assert response.json["background"] is None
    assert client.get("/anime_details?title=death+note").json == response.json
    expected = [{"title": "Death Note"}]
    if mal_id == "9999999":
        expected.insert(0, {"malId": 9999999})
    assert [request.kwargs["json"]["variables"] for request in post.call_args_list] == expected


@pytest.mark.parametrize("upstream_status", [429, None], ids=["rate-limited", "timeout"])
def test_anime_details_unavailable_response_is_cached(client, details_providers, upstream_status):
    post, _ = details_providers
    post.side_effect = [provider_response(status=upstream_status) if upstream_status else Timeout()]

    response = client.get("/anime_details?mal_id=1535")
    assert response.status_code == 200
    body = response.json
    assert body["mal_id"] == 1535
    assert body["synopsis"] is None
    assert body["background"] is None
    assert body["facts"]["studios"] == []
    assert body["characters"] == []
    assert client.get("/anime_details?mal_id=1535").json == body
    post.assert_called_once()


def test_episode_preview_resolves_title_and_reuses_cached_episode(client, details_providers):
    post, get = details_providers
    episode = {"number": 4, "canonicalTitle": "Pursuit", "airdate": "2006-10-25",
               "synopsis": "Episode synopsis"}
    get.side_effect = [
        provider_response([{"id": "1376"}]),
        provider_response([{"attributes": {"number": 3, "canonicalTitle": "Wrong episode"}},
                           {"attributes": episode}]),
    ]

    response = client.get("/episode_preview?title=Death+Note&episode=4&mal_id=1535")
    assert response.status_code == 200
    assert response.json == {
        "episode": 4, "title": "Pursuit", "aired": "2006-10-25", "filler": False,
        "recap": False, "synopsis": "Episode synopsis", "available": True,
    }
    assert client.get("/episode_preview?kitsu_id=1376&episode=4").json == response.json
    assert client.get("/episode_preview?mal_id=1535&episode=4").json == response.json
    headers = {"Accept": "application/vnd.api+json"}
    assert get.call_args_list == [
        call("https://kitsu.io/api/edge/anime", params={"filter[text]": "Death Note", "page[limit]": 1},
             headers=headers, timeout=6),
        call("https://kitsu.io/api/edge/anime/1376/episodes", params={"filter[number]": 4},
             headers=headers, timeout=6),
    ]
    post.assert_not_called()


@pytest.mark.parametrize("upstream_status", [404, None], ids=["not-found", "timeout"])
def test_episode_preview_unavailable_response_is_cached(client, details_providers, upstream_status):
    _, get = details_providers
    get.side_effect = [provider_response(status=upstream_status) if upstream_status else Timeout()]
    query = "/episode_preview?kitsu_id=1376&episode=99"

    response = client.get(query)
    assert response.status_code == 200
    assert response.json == {
        "episode": 99, "title": None, "aired": None, "filler": False,
        "recap": False, "synopsis": None, "available": False,
    }
    assert client.get(query).json == response.json
    get.assert_called_once_with(
        "https://kitsu.io/api/edge/anime/1376/episodes",
        params={"filter[number]": 99}, headers={"Accept": "application/vnd.api+json"}, timeout=6,
    )


def test_prediction_does_not_call_details_providers(client, details_providers):
    post, get = details_providers
    response = client.post("/predict_user_anime", json={"anime_data": {"mal_id": 1535, "episodes": 37}})

    assert response.status_code == 200
    post.assert_not_called()
    get.assert_not_called()
