# AGENTS.md — Anime Drop Predictor

## Project Overview
Anime Drop Predictor is a Flask + vanilla web application that estimates the episode at which a viewer is expected to drop an anime series (`predicted_drop_episode`). It resolves show metadata across a local 7,097-title corpus (`data/processed/cleaned_anime.csv`), `MODERN_ANIME_INDEX`, and the live Kitsu API. It builds a viewer profile from either a public MyAnimeList list or a six-question manual configuration and predicts with one scikit-learn pipeline.

## Tech Stack & Runtime Environment
- **Backend:** Python 3.14 / Flask (`api.py`), `scikit-learn==1.9.0` (must match the deployed pipeline), `pandas`, `numpy`, `joblib`, `requests`, and `flask-cors`.
- **Frontend:** Vanilla HTML/CSS/JS served statically from `web/` (`index.html`, `style.css`, `app.js`, `bg.js`).
- **OS & Shell:** Windows PowerShell 5.1 (use `;` instead of `&&` when chaining commands; avoid bare `python` if Windows PyManager intercepts it).

## Repository Map (Active Files Only)
- `api.py` serves `web/index.html` at `/` and exposes `GET /health`, `GET /search_anime`, `POST /predict_user_anime`, and `GET /model_info`. Prediction responses include model metrics and an explicit warning when a MyAnimeList lookup requires a baseline profile.
- `src/data/prepare.py` defines the shared feature contract and creates `data/processed/training_v2.csv` with leave-one-out viewer profiles. Cohort counts and quarantined labels are stored under `data/audit/`.
- `src/models/train.py` evaluates candidates on unseen users and titles and exports the winning pipeline, its metadata, and `reports/model_comparison.md`.
- `src/models/predict.py` loads the deployed artifacts on demand, applies the shared feature builder, and bounds predictions using the known episode count.
- `models/drop_predictor.joblib` is the deployed pipeline and follows the repository's Git LFS rules. `models/metadata.json` stores its schema, benchmark results, and public metrics. The public MAE and median AE each average the corresponding metric across the user and title splits.
- `web/` contains the static frontend and the rotating anime dials in `bg.js`.
- `tests/test_api.py` covers Flask routes and profile fallback behavior. `tests/test_pipeline.py` checks cohort invariants, shared features, and the deployed model.

## Run & Verification Commands
Start the Flask server from the repository root (`d:\MIT\Github repos\Placeholder-Name`):
```powershell
# Using repo venv with requirements.txt installed
& '.\venv\Scripts\python.exe' api.py

# Or using system Python 3.14 directly
& 'C:\Users\Harshith Saveesh\AppData\Local\Programs\Python\Python314\python.exe' api.py
```

Health check:
```powershell
Invoke-RestMethod -Uri 'http://127.0.0.1:5000/health'
# GET http://127.0.0.1:5000/health -> {"status": "healthy"}
```

Run tests:
```powershell
& 'C:\Users\Harshith Saveesh\AppData\Local\Programs\Python\Python314\python.exe' -m pytest tests/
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
- **UI & styling consistency:** Match existing dark-mode tokens in `web/style.css` (`--bg-dark: #0a0a0d`, `--panel-bg: rgba(15, 15, 20, 0.88)`, `--panel-border: rgba(255, 255, 255, 0.08)`, `--accent: #ff5a3c`), use zero emojis in UI copy, and keep zero placeholder/mockup handlers.
- **Keep `AGENTS.md` updated** whenever architecture, routes, or test commands change.
