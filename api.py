"""
Anime Episode Drop Predictor — Backend Service
Serves the web application and provides endpoints for anime search (local dataset + Kitsu API)
and user drop-episode estimation.

Usage:
    python api.py
"""

from html.parser import HTMLParser
from math import isfinite
from threading import Lock
from time import monotonic
from urllib.parse import quote

import requests
import pandas as pd
from flask import Flask, request, jsonify

from src.data.prepare import ROOT, build_user_profile, episode_count, normalize_genres
from src.models.predict import get_model_metadata, predict_drop_episode

app = Flask(__name__, static_folder="web", static_url_path="")

try:
    from flask_cors import CORS
    CORS(app)
except Exception:
    @app.after_request
    def add_cors_headers(response):
        response.headers["Access-Control-Allow-Origin"] = "*"
        response.headers["Access-Control-Allow-Headers"] = "Content-Type,Authorization"
        response.headers["Access-Control-Allow-Methods"] = "GET,POST,OPTIONS"
        return response

@app.route('/')
def index():
    return app.send_static_file('index.html')

# Dataset loading
anime_df_global = None
cleaned_path = ROOT / "data/processed/cleaned_anime.csv"
try:
    anime_df_global = pd.read_csv(cleaned_path).fillna("")
except (OSError, ValueError):
    app.logger.warning("Could not load the local anime catalog at %s", cleaned_path, exc_info=True)

# Fast lookup map from lowercase title to dataframe row
anime_name_map = {}
anime_id_map = {}
if anime_df_global is not None:
    for _, r in anime_df_global.iterrows():
        anime_id_map[int(r["anime_id"])] = r
        n_raw = str(r.get("name", "")).strip().lower()
        if n_raw:
            anime_name_map[n_raw] = r

# In-memory search and provider caches
_SEARCH_CACHE = {}
_DETAILS_CACHE = {}
_EPISODE_CACHE = {}
_DETAILS_CACHE_LOCK = Lock()
_DETAILS_CACHE_LIMIT = 512
_ANILIST_URL = "https://graphql.anilist.co"
_KITSU_BASE = "https://kitsu.io/api/edge"
_KITSU_HEADERS = {"Accept": "application/vnd.api+json"}
_ANIME_DETAILS_QUERY = """
query AnimeDetails($malId: Int, $title: String) {
  Media(idMal: $malId, search: $title, type: ANIME) {
    id
    idMal
    description(asHtml: false)
    studios(isMain: true) { nodes { name } }
    source
    season
    seasonYear
    duration
    averageScore
    popularity
    genres
    tags { name rank isMediaSpoiler }
    characters(sort: [ROLE, RELEVANCE], perPage: 6) {
      edges {
        role
        node { name { full } image { large } }
        voiceActors(language: JAPANESE) { name { full } }
      }
    }
  }
}
"""


# English to Romaji alias mapping for fast resolution
ENGLISH_ALIASES = {
    "attack on titan": "shingeki no kyojin",
    "aot": "shingeki no kyojin",
    "demon slayer": "kimetsu no yaiba",
    "my hero academia": "boku no hero academia",
    "mha": "boku no hero academia",
    "fullmetal alchemist": "fullmetal alchemist",
    "fma": "fullmetal alchemist",
    "fmab": "fullmetal alchemist: brotherhood",
    "your lie in april": "shigatsu wa kimi no uso",
    "future diary": "mirai nikki",
    "assassination classroom": "ansatsu kyoushitsu",
    "erased": "boku dake ga inai machi",
    "konosuba": "kono subarashii sekai ni shukufuku wo!",
    "parasyte": "kiseijuu: sei no kakuritsu",
    "seven deadly sins": "nanatsu no taizai",
    "spirited away": "sen to chihiro no kamikakushi",
    "vinland saga": "vinland saga",
    "haikyuu": "haikyuu!!",
    "mob psycho": "mob psycho 100",
    "mob psycho 100": "mob psycho 100",
    "death note": "death note",
    "steins gate": "steins;gate",
    "steins;gate": "steins;gate",
    "sword art online": "sword art online",
    "sao": "sword art online",
    "tokyo ghoul": "tokyo ghoul",
    "one punch man": "one punch man",
    "opm": "one punch man",
    "hunter x hunter": "hunter x hunter",
    "hxh": "hunter x hunter",
    "naruto": "naruto",
    "naruto shippuden": "naruto: shippuuden",
    "one piece": "one piece",
    "bleach": "bleach",
    "jujutsu kaisen": "jujutsu kaisen",
    "jjk": "jujutsu kaisen",
    "chainsaw man": "chainsaw man",
    "code geass": "code geass: hangyaku no lelouch",
    "cowboy bebop": "cowboy bebop",
    "re:zero": "re:zero kara hajimeru isekai seikatsu",
    "rezero": "re:zero kara hajimeru isekai seikatsu",
    "toradora": "toradora!",
    "clannad": "clannad",
    "fate zero": "fate/zero",
    "fate/zero": "fate/zero",
    "gintama": "gintama",
    "monster": "monster",
    "psycho-pass": "psycho-pass",
    "psycho pass": "psycho-pass",
    "neon genesis evangelion": "shin seiki evangelion",
    "evangelion": "shin seiki evangelion",
    "kaguya-sama": "kaguya-sama wa kokurasetai",
    "love is war": "kaguya-sama wa kokurasetai",
    "dr. stone": "dr. stone",
    "dr stone": "dr. stone",
    "black clover": "black clover",
    "fairy tail": "fairy tail",
    "overlord": "overlord",
    "mushoku tensei": "mushoku tensei",
    "no game no life": "no game no life",
    "ngnl": "no game no life",
    "classroom of the elite": "youkoso jitsuryoku shijou shugi no kyoushitsu e",
    "cote": "youkoso jitsuryoku shijou shugi no kyoushitsu e",
    "rascal does not dream": "seishun buta yarou wa bunny girl senpai no yume wo minai",
    "bunny girl senpai": "seishun buta yarou wa bunny girl senpai no yume wo minai",
    "fire force": "enen no shouboutai",
    "blue exorcist": "ao no exorcist",
    "shield hero": "tate no yuusha no nariagari",
    "the rising of the shield hero": "tate no yuusha no nariagari",
    "tokyo revengers": "tokyo revengers",
    "spy x family": "spy x family",
    "bocchi the rock": "bocchi the rock!",
    "cyberpunk": "cyberpunk: edgerunners",
    # Classics often searched by English name
    "tatami galaxy": "yojouhan shinwa taikei",
    "the tatami galaxy": "yojouhan shinwa taikei",
    "tatami time machine blues": "yojouhan time machine blues",
    "ping pong": "ping pong the animation",
    "ping pong the animation": "ping pong the animation",
    "welcome to the nhk": "nhk ni youkoso!",
    "nhk": "nhk ni youkoso!",
    "serial experiments lain": "serial experiments lain",
    "lain": "serial experiments lain",
    "flcl": "flcl",
    "fooly cooly": "flcl",
    "samurai champloo": "samurai champloo",
    "paranoia agent": "mousou dairinin",
    "a silent voice": "koe no katachi",
    "your name": "kimi no na wa.",
    "kimi no na wa": "kimi no na wa.",
    "howl's moving castle": "hauru no ugoku shiro",
    "howls moving castle": "hauru no ugoku shiro",
    "princess mononoke": "mononoke hime",
    "ghost in the shell": "koukaku kidoutai",
    "gits": "koukaku kidoutai",
    "haruhi": "suzumiya haruhi no yuuutsu",
    "the melancholy of haruhi": "suzumiya haruhi no yuuutsu",
    "angel beats": "angel beats!",
    "clannad after story": "clannad: after story",
    "anohana": "ano hi mita hana no namae wo bokutachi wa mada shiranai.",
    "ano hana": "ano hi mita hana no namae wo bokutachi wa mada shiranai.",
    "made in abyss": "made in abyss",
    "violet evergarden": "violet evergarden",
    "mushishi": "mushishi",
    "natsume's book of friends": "natsume yuujinchou",
    "natsume book of friends": "natsume yuujinchou",
    "march comes in like a lion": "3-gatsu no lion",
    "3-gatsu no lion": "3-gatsu no lion",
    "fruits basket": "fruits basket",
    "legend of galactic heroes": "ginga eiyuu densetsu",
    "logh": "ginga eiyuu densetsu",
    "legend of the galactic heroes": "ginga eiyuu densetsu",
    "gurren lagann": "tengen toppa gurren-lagann",
    "ttgl": "tengen toppa gurren-lagann",
    "nge": "shin seiki evangelion",
    "katanagatari": "katanagatari",
    "bakemonogatari": "bakemonogatari",
    "monogatari": "bakemonogatari",
    "nichijou": "nichijou",
    "daily lives of high school boys": "danshi koukousei no nichijou",
    "jojo": "jojo no kimyou na bouken",
    "jojos bizarre adventure": "jojo no kimyou na bouken",
    "jojo's bizarre adventure": "jojo no kimyou na bouken",
    "berserk": "berserk",
    "dororo": "dororo",
    "dorohedoro": "dorohedoro",
    "wonder egg priority": "wonder egg priority",
    "vivy": "vivy: fluorite eye's song",
    "odd taxi": "odd taxi",
    "ranking of kings": "ousama ranking",
    "lycoris recoil": "lycoris recoil",
    "yuri on ice": "yuri!!! on ice",
    "sk8 the infinity": "sk8 the infinity",
    "blue period": "blue period",
    "tensura": "tensei shitara slime datta ken",
    "slime isekai": "tensei shitara slime datta ken",
    "that time i got reincarnated as a slime": "tensei shitara slime datta ken",
    "jobless reincarnation": "mushoku tensei: jobless reincarnation",
    "mushoku tensei jobless reincarnation": "mushoku tensei: jobless reincarnation",
    "tower of god": "tower of god",
    "log horizon": "log horizon",
    "dungeon meshi": "dungeon meshi",
    "delicious in dungeon": "dungeon meshi",
    "frieren": "sousou no frieren",
    "sousou no frieren": "sousou no frieren",
    "blue lock": "blue lock",
    "bleach tybw": "bleach: sennen kessen-hen",
    "bleach thousand year blood war": "bleach: sennen kessen-hen",
    "aot final season": "shingeki no kyojin: the final season",
    "attack on titan final season": "shingeki no kyojin: the final season",
    "oshi no ko": "oshi no ko",
    "dandadan": "dandadan",
}

# Pre-indexed entries for modern series (2021-2026) for instant zero-latency search
def _poster_images(url):
    return {"jpg": dict.fromkeys(("image_url", "small_image_url", "large_image_url"), url)}


MODERN_ANIME_INDEX = [
    {
        "mal_id": 52991,
        "images": _poster_images("https://media.kitsu.app/anime/46474/poster_image/medium-23e1293e41a0b54b6621eb589c3f0d62.jpeg"),
        "title": "Frieren: Beyond Journey's End (Sousou no Frieren)",
        "score": 9.38,
        "episodes": 28,
        "year": 2023,
        "in_dataset": False,
        "genres": [{"name": "Adventure"}, {"name": "Fantasy"}],
    },
    {
        "mal_id": 44511,
        "images": _poster_images("https://cdn.myanimelist.net/images/anime/1806/126216l.jpg"),
        "title": "Chainsaw Man",
        "score": 8.52,
        "episodes": 12,
        "year": 2022,
        "in_dataset": False,
        "genres": [{"name": "Action"}, {"name": "Supernatural"}],
    },
    {
        "mal_id": 50709,
        "images": _poster_images("https://cdn.myanimelist.net/images/anime/1441/122795l.jpg"),
        "title": "Spy x Family",
        "score": 8.54,
        "episodes": 25,
        "year": 2022,
        "in_dataset": False,
        "genres": [{"name": "Action"}, {"name": "Comedy"}],
    },
    {
        "mal_id": 52034,
        "images": _poster_images("https://cdn.myanimelist.net/images/anime/1812/134736l.jpg"),
        "title": "Oshi no Ko",
        "score": 8.67,
        "episodes": 11,
        "year": 2023,
        "in_dataset": False,
        "genres": [{"name": "Drama"}, {"name": "Mystery"}],
    },
    {
        "mal_id": 52299,
        "images": _poster_images("https://cdn.myanimelist.net/images/anime/1247/145715l.jpg"),
        "title": "Solo Leveling",
        "score": 8.35,
        "episodes": 12,
        "year": 2024,
        "in_dataset": False,
        "genres": [{"name": "Action"}, {"name": "Fantasy"}],
    },
    {
        "mal_id": 47917,
        "images": _poster_images("https://cdn.myanimelist.net/images/anime/1448/127956l.jpg"),
        "title": "Bocchi the Rock!",
        "score": 8.82,
        "episodes": 12,
        "year": 2022,
        "in_dataset": False,
        "genres": [{"name": "Comedy"}, {"name": "Music"}],
    },
    {
        "mal_id": 42310,
        "images": _poster_images("https://cdn.myanimelist.net/images/anime/1818/126435l.jpg"),
        "title": "Cyberpunk: Edgerunners",
        "score": 8.58,
        "episodes": 10,
        "year": 2022,
        "in_dataset": False,
        "genres": [{"name": "Action"}, {"name": "Sci-Fi"}],
    },
    {
        "mal_id": 57334,
        "title": "Dandadan",
        "score": 8.65,
        "episodes": 12,
        "year": 2024,
        "in_dataset": False,
        "images": _poster_images("https://media.kitsu.app/anime/poster_images/47854/medium.jpg"),
        "genres": [{"name": "Action"}, {"name": "Comedy"}],
    }
]


# Retain cached artwork for local search when Kitsu is unavailable.
_ARCHIVE_POSTER_URLS = {
    1: "https://cdn.myanimelist.net/images/anime/4/19644l.jpg",
    20: "https://cdn.myanimelist.net/images/anime/13/17405l.jpg",
    21: "https://cdn.myanimelist.net/images/anime/6/73245l.jpg",
    1535: "https://cdn.myanimelist.net/images/anime/9/9453l.jpg",
    1575: "https://cdn.myanimelist.net/images/anime/5/50331l.jpg",
    1735: "https://cdn.myanimelist.net/images/anime/3/25941l.jpg",
    4224: "https://cdn.myanimelist.net/images/anime/13/22128l.jpg",
    5114: "https://cdn.myanimelist.net/images/anime/1223/96541l.jpg",
    7785: "https://media.kitsu.app/anime/5122/poster_image/medium-54878f1d685751f1e02cd570198ba517.jpeg",
    8985: "https://media.kitsu.app/anime/5561/poster_image/medium-08bb8fdb294f77d06279176a1893b213.jpeg",
    9253: "https://cdn.myanimelist.net/images/anime/5/73199l.jpg",
    11061: "https://cdn.myanimelist.net/images/anime/11/33657l.jpg",
    11757: "https://cdn.myanimelist.net/images/anime/11/39717l.jpg",
    16498: "https://cdn.myanimelist.net/images/anime/10/47347l.jpg",
    19815: "https://cdn.myanimelist.net/images/anime/10/51723l.jpg",
    20507: "https://cdn.myanimelist.net/images/anime/11/73271l.jpg",
    22319: "https://cdn.myanimelist.net/images/anime/5/64449l.jpg",
    23273: "https://cdn.myanimelist.net/images/anime/3/67177l.jpg",
    30276: "https://cdn.myanimelist.net/images/anime/12/76049l.jpg",
    31240: "https://cdn.myanimelist.net/images/anime/1522/128039l.jpg",
    31964: "https://cdn.myanimelist.net/images/anime/10/76201l.jpg",
    37521: "https://cdn.myanimelist.net/images/anime/1548/99986l.jpg",
    38000: "https://cdn.myanimelist.net/images/anime/1286/99889l.jpg",
    40748: "https://cdn.myanimelist.net/images/anime/1171/109222l.jpg",
}
_ARCHIVE_POSTER_URLS.update({
    entry["mal_id"]: entry["images"]["jpg"]["image_url"] for entry in MODERN_ANIME_INDEX
})


def _number_or_none(value):
    try:
        number = float(value)
    except (ValueError, TypeError):
        return None
    return number if isfinite(number) else None


def _known_episode_count(anime_meta):
    episodes = episode_count(anime_meta)
    return int(episodes) if isfinite(episodes) else None


@app.route('/search_anime', methods=['GET'])
def search_anime():
    """Search curated releases, the live Kitsu catalog, and locally archived titles."""
    raw_query = request.args.get("q", "").strip()
    if not raw_query:
        return jsonify({"data": []})

    cache_key = raw_query.lower()
    if cache_key in _SEARCH_CACHE:
        return jsonify({"data": _SEARCH_CACHE[cache_key]})

    q_lower = cache_key
    search_terms = [q_lower]
    for alias_k, canonical in ENGLISH_ALIASES.items():
        if alias_k in q_lower or q_lower in alias_k:
            if canonical not in search_terms:
                search_terms.append(canonical)

    results = []
    seen_keys = set()

    # 1. Check modern pre-index first
    for item in MODERN_ANIME_INDEX:
        for t in search_terms:
            if t in item["title"].lower():
                k = item["title"].lower()
                if k not in seen_keys:
                    results.append(item)
                    seen_keys.add(k)
                break

    # 2. Live Kitsu Anime API — provides real posters and dual English/Romaji naming
    try:
        kitsu_url = f"https://kitsu.io/api/edge/anime?filter[text]={quote(raw_query)}&page[limit]=6"
        resp = requests.get(kitsu_url, headers={"Accept": "application/vnd.api+json"}, timeout=2.2)
        if resp.status_code == 200:
            k_data = resp.json().get("data", [])
            for item in k_data:
                attr = item.get("attributes", {})
                canonical = (attr.get("canonicalTitle") or "").strip()
                en_title = (attr.get("titles", {}).get("en") or "").strip()
                en_jp = (attr.get("titles", {}).get("en_jp") or "").strip()

                # Check cross-reference against local training dataset
                matched_row = None
                for candidate in [en_jp.lower(), canonical.lower(), en_title.lower()]:
                    if candidate and candidate in anime_name_map:
                        matched_row = anime_name_map[candidate]
                        break
                    # Also check alias map
                    if candidate and candidate in ENGLISH_ALIASES:
                        canon_alias = ENGLISH_ALIASES[candidate]
                        if canon_alias in anime_name_map:
                            matched_row = anime_name_map[canon_alias]
                            break

                posters = attr.get("posterImage") or {}
                poster_url = posters.get("medium") or posters.get("original")

                if matched_row is not None:
                    db_id = int(matched_row.get("anime_id", 0))
                    db_name = str(matched_row.get("name", "")).strip()
                    display_title = (
                        f"{en_title or canonical} ({db_name})"
                        if en_title and en_title.lower() != db_name.lower()
                        else (en_title or canonical or db_name)
                    )
                    clean_title = display_title.replace("\ufffd", "'").replace("`", "'")

                    if clean_title.lower() in seen_keys:
                        continue
                    seen_keys.add(clean_title.lower())

                    score_val = _number_or_none(matched_row.get("score"))
                    ep_val = _known_episode_count(matched_row)
                    year_val = _number_or_none(matched_row.get("release_year"))
                    poster_url = poster_url or _ARCHIVE_POSTER_URLS.get(db_id)

                    genres_str = str(matched_row.get("genres", ""))
                    genres = [{"name": g.strip()} for g in genres_str.split(",") if g.strip()]

                    results.append({
                        "mal_id": db_id,
                        "title": clean_title,
                        "score": score_val,
                        "episodes": ep_val,
                        "year": year_val,
                        "in_dataset": True,
                        "images": _poster_images(poster_url),
                        "members": _number_or_none(matched_row.get("members")),
                        "genres": genres,
                        "stats": {
                            "plan_to_watch": int(matched_row.get("Plan to Watch", 0) or 0),
                            "dropped": int(matched_row.get("dropped", 0) or 0)
                        }
                    })
                else:
                    # Outside historical training corpus — live API catalog entry
                    chosen_title = en_title if en_title else canonical
                    if not chosen_title:
                        continue
                    clean_title = chosen_title.replace("\ufffd", "'").replace("`", "'")

                    if clean_title.lower() in seen_keys:
                        continue
                    seen_keys.add(clean_title.lower())

                    raw_rating = _number_or_none(attr.get("averageRating"))
                    score_calc = round(raw_rating / 10.0, 2) if raw_rating is not None else None
                    eps = _known_episode_count({"episodes": attr.get("episodeCount")})
                    start_date = attr.get("startDate") or ""
                    year_val = int(start_date[:4]) if len(start_date) >= 4 and start_date[:4].isdigit() else None
                    k_id = int(item["id"])

                    results.append({
                        "mal_id": k_id,
                        "kitsu_id": k_id,
                        "title": clean_title,
                        "score": score_calc,
                        "episodes": eps,
                        "year": year_val,
                        "in_dataset": False,
                        "images": _poster_images(poster_url),
                        "members": _number_or_none(attr.get("userCount")),
                        "genres": [],
                        "stats": {},
                    })
    except Exception as err:
        print(f"[!] Kitsu query error: {err}")

    # 3. Fallback to local dataset if fewer than 4 results found
    if len(results) < 4 and anime_df_global is not None:
        mask = pd.Series(False, index=anime_df_global.index)
        for t in search_terms:
            mask = mask | anime_df_global["name"].astype(str).str.lower().str.contains(t, na=False, regex=False)
        matches = anime_df_global[mask].sort_values("members", ascending=False).head(4)

        for _, row in matches.iterrows():
            title_str = str(row.get("name", "Unknown")).strip()
            if title_str.lower() in seen_keys:
                continue
            seen_keys.add(title_str.lower())

            anime_id = int(row.get("anime_id", 0))
            genres_str = str(row.get("genres", ""))
            genres = [{"name": g.strip()} for g in genres_str.split(",") if g.strip()]

            score_val = _number_or_none(row.get("score"))
            ep_val = _known_episode_count({"episodes": row.get("episodes")})
            year = _number_or_none(row.get("release_year"))
            poster = _ARCHIVE_POSTER_URLS.get(anime_id)

            results.append({
                "mal_id": anime_id,
                "title": title_str,
                "score": score_val,
                "episodes": ep_val,
                "year": year,
                "in_dataset": True,
                "images": _poster_images(poster),
                "members": _number_or_none(row.get("members")),
                "genres": genres,
                "stats": {
                    "plan_to_watch": int(row.get("Plan to Watch", 0) or 0),
                    "dropped": int(row.get("dropped", 0) or 0)
                }
            })

    final_results = results[:8]
    if len(_SEARCH_CACHE) > 200:
        _SEARCH_CACHE.clear()
    _SEARCH_CACHE[cache_key] = final_results
    return jsonify({"data": final_results})


class MALProfileError(ValueError):
    """A MyAnimeList profile lookup failure that can be shown to the user."""


def compute_user_features(username: str, target_anime_id=None) -> dict:
    """Fetch and normalize public MAL TV history before applying the shared profile logic."""
    url = f"https://myanimelist.net/animelist/{quote(username, safe='')}/load.json"
    response = requests.get(url, params={"status": 7}, timeout=6)

    if response.status_code == 404:
        raise MALProfileError("MyAnimeList could not find that profile. Check the username.")
    if response.status_code in (401, 403):
        raise MALProfileError("MyAnimeList did not allow access to that list. Check that it is public.")
    if response.status_code != 200:
        raise MALProfileError("MyAnimeList could not load that list. Check the username and list privacy.")
    try:
        data = response.json()
    except ValueError as exc:
        raise MALProfileError("MyAnimeList returned an unreadable list. Check that the profile is public.") from exc
    if not isinstance(data, list) or not data:
        raise MALProfileError("The MyAnimeList anime list is empty or private.")

    history = {}
    for item in data:
        if not isinstance(item, dict):
            continue
        anime_id = _number_or_none(item.get("anime_id"))
        status = _number_or_none(item.get("status"))
        if anime_id is None or status is None:
            continue
        catalog = anime_id_map.get(anime_id)
        catalog_type = catalog.get("type") if catalog is not None else None
        media_type = item.get("anime_media_type_string") or catalog_type
        if str(media_type).strip().casefold() != "tv":
            continue
        episodes = _known_episode_count(catalog) if catalog is not None else None
        history[anime_id] = {
            "anime_id": anime_id,
            "watching_status": status,
            "watched_episodes": item.get("num_watched_episodes"),
            "episode_count": episodes or _known_episode_count({"episodes": item.get("anime_num_episodes")}),
            "airing_status": {1: "ongoing", 2: "completed"}.get(_number_or_none(item.get("anime_airing_status"))),
        }
    if not history:
        raise MALProfileError("The MyAnimeList anime list has no usable TV entries.")
    profile = build_user_profile(pd.DataFrame(history.values()), target_anime_id=target_anime_id)
    return {key: value if pd.notna(value) else None for key, value in profile.items()}


DEFAULT_PROFILE = {
    "user_history_size": "10-50",
    "user_completion_rate": "medium",
    "user_avr_drop_ep": "midway",
    "drops_slow_start": 0,
    "length_tolerance": "long",
    "status_preference": "completed",
}


@app.route('/predict_user_anime', methods=['POST'])
def predict_user_anime():
    """Return the estimate, historical comparison, and input factors for the selected title."""
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict) or not isinstance(payload.get("anime_data"), dict):
        return jsonify({"error": "Missing or invalid anime data parameters."}), 400

    anime_data = payload["anime_data"]
    anime_meta = {**anime_data, "genres": sorted(normalize_genres(anime_data.get("genres")))}
    custom_profile = payload.get("custom_user_features")
    if custom_profile is not None and not isinstance(custom_profile, dict):
        return jsonify({"error": "Manual profile must be a JSON object."}), 400

    username = str(payload.get("mal_username") or "").strip()
    user_features = DEFAULT_PROFILE.copy()
    profile_source = "Standard Default Profile"
    profile_warning = None

    if custom_profile:
        user_features.update({key: custom_profile[key] for key in DEFAULT_PROFILE if key in custom_profile})
        profile_source = "Manual Configuration"
    elif username:
        # Unmatched Kitsu results carry a provider-specific ID for the existing frontend.
        target_id = None if anime_meta.get("kitsu_id") is not None else _number_or_none(anime_meta.get("mal_id"))
        try:
            user_features = compute_user_features(username, target_anime_id=target_id)
            profile_source = f"MyAnimeList Profile ({username})"
        except MALProfileError as exc:
            profile_warning = f"{exc} This prediction uses a baseline profile."
        except requests.exceptions.Timeout:
            profile_warning = "The MyAnimeList lookup timed out. This prediction uses a baseline profile."
        except requests.exceptions.RequestException:
            profile_warning = "The MyAnimeList anime list could not be loaded. This prediction uses a baseline profile."
        except Exception:
            app.logger.exception("Could not build a profile from the MyAnimeList response")
            profile_warning = "The MyAnimeList anime list could not be processed. This prediction uses a baseline profile."
        if profile_warning:
            profile_source = "Baseline Profile (Public List Unavailable)"

    try:
        prediction = predict_drop_episode(anime_meta, user_features)
    except Exception:
        app.logger.exception("Drop prediction failed")
        return jsonify({"error": "The drop prediction model is unavailable."}), 503

    return jsonify({
        **prediction,
        "total_episodes": _known_episode_count(anime_meta),
        "profile_source": profile_source,
        "profile_fallback": profile_warning is not None,
        "profile_warning": profile_warning,
        "user_features": user_features,
        "user_features_calculated": True,
    })


def _cached_provider_result(cache, key, load):
    with _DETAILS_CACHE_LOCK:
        entry = cache.get(key)
        if entry and entry[0] > monotonic():
            return entry[1]

    try:
        data = load()
    except (requests.exceptions.RequestException, ValueError):
        data = None

    ttl = 3600 if data is not None else 15
    with _DETAILS_CACHE_LOCK:
        cache.pop(key, None)
        if len(cache) >= _DETAILS_CACHE_LIMIT:
            cache.pop(next(iter(cache)))
        cache[key] = (monotonic() + ttl, data)
    return data


def _positive_int(value):
    try:
        number = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if number > 0 else None


def _object_items(value):
    return [item for item in value if isinstance(item, dict)] if isinstance(value, list) else []


def _optional_text(value):
    return (value.strip() or None) if isinstance(value, str) else None


def _as_object(value):
    return value if isinstance(value, dict) else {}


class _DescriptionParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag == "br":
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in ("p", "div", "li"):
            self.parts.append("\n")


def _plain_description(value):
    if not isinstance(value, str):
        return None
    parser = _DescriptionParser()
    parser.feed(value)
    parser.close()
    return _optional_text("".join(parser.parts))


def _provider_data(method, url, **kwargs):
    response = method(url, timeout=6, **kwargs)
    response.raise_for_status()
    return _as_object(response.json()).get("data")


def _anilist_media(*, mal_id=None, title=None):
    key = ("mal_id", mal_id) if mal_id else ("title", title.casefold())
    variables = {"malId": mal_id} if mal_id else {"title": title}

    def load():
        data = _provider_data(requests.post, _ANILIST_URL, json={"query": _ANIME_DETAILS_QUERY, "variables": variables})
        return _as_object(data).get("Media")

    return _as_object(_cached_provider_result(_DETAILS_CACHE, key, load))


def _anime_characters(anime):
    entries = _object_items(_as_object(anime.get("characters")).get("edges"))
    entries.sort(key=lambda edge: edge.get("role") != "MAIN")
    characters = []
    for entry in entries:
        character = _as_object(entry.get("node"))
        name = _optional_text(_as_object(character.get("name")).get("full"))
        if not name:
            continue
        role = _optional_text(entry.get("role"))
        actors = _object_items(entry.get("voiceActors"))
        actor_names = (_optional_text(_as_object(actor.get("name")).get("full")) for actor in actors)
        characters.append({
            "name": name,
            "role": role.title() if role else None,
            "image_url": _optional_text(_as_object(character.get("image")).get("large")),
            "voice_actor": next((actor for actor in actor_names if actor), None),
        })
        if len(characters) == 6:
            break
    return characters


@app.route('/anime_details', methods=['GET'])
def anime_details():
    mal_id = _positive_int(request.args.get("mal_id"))
    title = request.args.get("title", "").strip()
    anime = _anilist_media(mal_id=mal_id) if mal_id else {}
    if not anime and title:
        anime = _anilist_media(title=title)

    studios = _object_items(_as_object(anime.get("studios")).get("nodes"))
    source = _optional_text(anime.get("source"))
    season = _optional_text(anime.get("season"))
    duration = _positive_int(anime.get("duration"))
    score = _positive_int(anime.get("averageScore"))
    tags = [(_positive_int(tag.get("rank")) or 0, _optional_text(tag.get("name")))
            for tag in _object_items(anime.get("tags")) if tag.get("isMediaSpoiler") is False]
    tags = sorted(((rank, name) for rank, name in tags if name), reverse=True)
    background = ", ".join(name for _, name in tags[:3])
    return jsonify({
        "mal_id": _positive_int(anime.get("idMal")) if anime else mal_id,
        "synopsis": _plain_description(anime.get("description")),
        "background": background or None,
        "facts": {
            "studios": [studio["name"] for studio in studios if _optional_text(studio.get("name"))],
            "source": source.replace("_", " ").title() if source else None,
            "season": season.lower() if season else None,
            "year": anime.get("seasonYear"),
            "duration": f"{duration} min per ep" if duration else None,
            "rating": f"{score}/100" if score else None,
            "rank": None,
            "popularity": anime.get("popularity"),
            "demographics": [],
            "themes": [genre for genre in (anime.get("genres") or []) if _optional_text(genre)]
                      if isinstance(anime.get("genres"), list) else [],
        },
        "characters": _anime_characters(anime),
    })


def _kitsu_data(path, params):
    return _object_items(_provider_data(requests.get, _KITSU_BASE + path, params=params, headers=_KITSU_HEADERS))


def _resolve_kitsu_id(title):
    def load():
        matches = _kitsu_data("/anime", {"filter[text]": title, "page[limit]": 1})
        return _positive_int(matches[0].get("id")) if matches else None

    return _cached_provider_result(_EPISODE_CACHE, ("title", title.casefold()), load)


def _kitsu_episode(kitsu_id, episode):
    def load():
        rows = _kitsu_data(f"/anime/{kitsu_id}/episodes", {"filter[number]": episode})
        for row in rows:
            details = _as_object(row.get("attributes"))
            if _positive_int(details.get("number")) == episode:
                return details
        return None

    return _as_object(_cached_provider_result(_EPISODE_CACHE, ("episode", kitsu_id, episode), load))


@app.route('/episode_preview', methods=['GET'])
def episode_preview():
    episode = _positive_int(request.args.get("episode"))
    kitsu_id = _positive_int(request.args.get("kitsu_id"))
    if episode and not kitsu_id:
        title = request.args.get("title", "").strip()
        if not title:
            mal_id = _positive_int(request.args.get("mal_id"))
            catalog = anime_id_map.get(mal_id)
            title = _optional_text(catalog.get("name")) if catalog is not None else None
        if title:
            kitsu_id = _resolve_kitsu_id(title)

    details = _kitsu_episode(kitsu_id, episode) if kitsu_id and episode else {}
    titles = _as_object(details.get("titles"))
    return jsonify({
        "episode": episode,
        "title": _optional_text(details.get("canonicalTitle") or titles.get("en_us")
                               or titles.get("en_jp") or titles.get("ja_jp")),
        "aired": _optional_text(details.get("airdate")),
        "filler": False,
        "recap": False,
        "synopsis": _optional_text(details.get("synopsis") or details.get("description")),
        "available": bool(details),
    })


@app.route('/model_info', methods=['GET'])
def model_info():
    try:
        return jsonify(get_model_metadata())
    except (OSError, ValueError):
        app.logger.exception("Model metadata could not be loaded")
        return jsonify({"error": "Model metadata is unavailable."}), 503


@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "healthy"})

if __name__ == '__main__':
    print("\n" + "=" * 60)
    print("  Anime Episode Drop Predictor")
    print("  Running on: http://127.0.0.1:5000")
    print("=" * 60 + "\n")
    app.run(host='0.0.0.0', port=5000, debug=False)
