# AGENTS.md — Anime Drop Predictor

## Project Overview
Anime Drop Predictor is a Flask + vanilla web application that estimates the episode at which a viewer is expected to drop an anime series (`predicted_drop_episode`). It resolves show metadata across a local 7,097-title corpus (`data/processed/cleaned_anime.csv`), `MODERN_ANIME_INDEX`, and the live Kitsu API. It builds a viewer profile from either a public MyAnimeList list or a six-question manual configuration and predicts with one scikit-learn pipeline.

## Tech Stack & Runtime Environment
- **Backend:** Python 3.14 / Flask (`api.py`), `scikit-learn==1.9.0` (must match the deployed pipeline), `pandas`, `numpy`, `joblib`, `requests`, and `flask-cors`.
- **Frontend:** Vanilla HTML/CSS/JS served statically from `web/` (`index.html`, `style.css`, `app.js`).
- **OS & Shell:** Windows PowerShell 5.1 (use `;` instead of `&&` when chaining commands; avoid bare `python` if Windows PyManager intercepts it).

## Repository Map (Active Files Only)
- `api.py` serves `web/index.html` at `/` and exposes `GET /health`, `GET /search_anime`, `POST /predict_user_anime`, and `GET /model_info`. Prediction responses include model metrics, historical drop comparisons, input-based reasons, and a warning when a MyAnimeList lookup requires a baseline profile.
- `GET /anime_details?mal_id=<id>&title=<title>` fetches the overview, facts, and cast using AniList GraphQL. `GET /episode_preview?kitsu_id=<id>&episode=<ep>&title=<title>` fetches episode details and synopsis using Kitsu REST. Both routes cache provider lookups, support title resolution, and use a six-second request timeout. The client requests details data separately from prediction.
- `src/data/prepare.py` defines the shared feature contract and creates `data/processed/training_v2.csv` with leave-one-out viewer profiles. Its local inputs are `data/raw/anime_2020_corrected.csv` and `data/raw/animelist.csv`. Cohort counts and quarantined labels are stored under `data/audit/`.
- `src/models/train.py` evaluates candidates on unseen users and titles and exports the winning pipeline, its metadata, and `reports/model_comparison.md`.
- `src/models/predict.py` loads the deployed artifacts on demand, applies the shared feature builder, and bounds predictions using the known episode count. Historical comparisons use the cached local `training_v2.csv` with one observed drop per viewer in each comparison group.
- `models/drop_predictor.joblib` is the deployed pipeline and follows the repository's Git LFS rules. `models/metadata.json` stores its schema, benchmark results, and public metrics. The public MAE and median AE each average the corresponding metric across the user and title splits.
- `web/` contains the static frontend, the SVG drop distribution chart, and the anime and episode details views.
- `reports/` contains the historical data audit and the deployed model benchmark. The README documents setup, API usage, and limitations.
- `tests/test_api.py` covers Flask routes, profile fallback behavior, and mocked AniList and Kitsu responses. `tests/test_pipeline.py` checks cohort invariants, shared features, and the deployed model.

## Run & Verification Commands
Start the Flask server from the repository root:
```powershell
# Use Python 3.14 with requirements.txt installed and the model materialized via Git LFS
& '.\venv\Scripts\python.exe' api.py
```

Health check:
```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:5000/health'
# GET http://127.0.0.1:5000/health -> {"status": "healthy"}
```

Run tests:
```powershell
& '.\venv\Scripts\python.exe' -m pytest tests/
# Or when venv is activated: pytest tests/
```

Rebuild and verify the v2 offline pipeline before running its artifact tests:
```powershell
& '.\venv\Scripts\python.exe' -m src.data.prepare
& '.\venv\Scripts\python.exe' -m src.models.train
& '.\venv\Scripts\python.exe' -m pytest tests/test_pipeline.py
```

Run the serving-safe feature ablation against the existing benchmark:
```powershell
& '.\venv\Scripts\python.exe' -m src.models.train --ablation
```

## Guardrails & Constraints
- **Model compatibility:** Keep the scikit-learn pin aligned with the deployed pipeline. Re-export the pipeline and its metadata together after changes to the training schema.
- **UI & styling consistency:** Use the dark-mode tokens in `web/style.css` (`--bg-dark: #0D0D12`, `--panel-bg: #15151E`, `--text-primary: #F4F1EA`, `--accent: #FF1E2D`). Keep UI copy free of emoji and connect controls to real behavior.
- **Keep `AGENTS.md` updated** whenever architecture, routes, or test commands change.
