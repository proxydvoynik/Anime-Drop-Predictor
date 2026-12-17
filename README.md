# Anime Drop Predictor

Built by [@kaushikDacharya](https://github.com/kaushikDacharya) and [@proxydvoynik](https://github.com/proxydvoynik).

If you end up dropping an anime, how many episodes will you watch first? Pick a show and enter your public MyAnimeList (MAL) username, or answer six questions about your viewing habits. The app estimates a stopping point and shows how it compares with where other viewers quit. It only learns from recorded drops, so it can't tell you how likely you are to finish the show.

## Run it locally

You'll need Python 3.14 and Git LFS. From the repo root, run `git lfs install` and `git lfs pull` to download the trained model. The requirements pin scikit-learn to `1.9.0`, the version used to train it.

**PowerShell**

```powershell
py -3.14 -m venv venv
& '.\venv\Scripts\python.exe' -m pip install -r requirements.txt
& '.\venv\Scripts\python.exe' api.py
```

**Bash**

```bash
python3.14 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python api.py
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000). Flask serves the HTML, CSS, and JavaScript directly. You don't need API keys or a frontend build step.

The CSVs aren't included in Git. You can make predictions with the downloaded model. For offline title search, put the local catalog at `data/processed/cleaned_anime.csv`. The drop chart uses `data/processed/training_v2.csv`, which you can rebuild with the commands below.

## What you see in the app

Search uses a built-in list of titles, the local catalog, and Kitsu. Once you pick a show, the dashboard loads its overview and cast from AniList. If MAL can't read your list, the app tells you why and uses a baseline profile.

Alongside the predicted episode, you'll see a few facts about the inputs, like whether the series fits your usual length preference. The chart uses drops for that specific title when at least 15 viewers qualify. Otherwise it compares shows of similar length, or shows of any length if the episode count is unknown. You can also reveal a spoiler-blurred synopsis from Kitsu for the episode nearest your estimate.

## How we built the dataset

We started with **17,562 titles** in the corrected anime catalog and **1,048,575 viewing-list entries**. Of those entries, **37,217** were TV series marked as dropped. We used the number of episodes watched as the target, removed **6,353** entries with zero episodes watched, and set aside **5** where someone reported watching more episodes than the show had. That left **30,859 drops across 2,102 viewers and 2,655 titles**. [Data audit](reports/eda_summary.md)

One easy mistake here is letting the answer slip into the profile. If someone dropped a show at episode 3, including it in their average drop episode would give the model a hint about the answer. The preparation script leaves each target entry out before calculating that viewer's habits from their other TV entries.

Training and prediction call the same feature builder. It combines the show's score, episode count, year, and 22 genre flags with six viewer habits and a flag for whether the show's length fits the viewer. Missing scores stay missing until preprocessing. User and anime IDs are used to split the data and stay out of the model inputs. [Preparation code](src/data/prepare.py) · [Prediction code](src/models/predict.py)

## How well does it work?

We compared a median baseline, Ridge, Random Forest, Extra Trees, and several gradient boosting models. We ran five-fold cross-validation twice, first holding out entire viewers and then entire titles. The histogram gradient boosting model with absolute-error loss had the lowest mean absolute error (MAE) averaged across the two runs. All errors below are in episodes.

| Held out | Baseline MAE | Model MAE | Model median absolute error |
| --- | ---: | ---: | ---: |
| Viewers | 8.434 | 6.920 | 1.909 |
| Titles | 8.434 | 6.975 | 1.899 |

We also tried six extra features. Counting genres helped on unseen viewers but made predictions worse on unseen titles. None of the additions improved average MAE by at least 0.001 episodes without hurting either split, so we kept the original inputs. The final pipeline was fit on all 30,859 rows. [Training code](src/models/train.py) · [Full comparison and experiments](reports/model_comparison.md) · [Model metadata](models/metadata.json)

### Where it struggles

- **Late drops are hard to predict.** On held-out titles, the model missed by 2.045 episodes on average when someone quit in episodes 1–3. For people who watched 13 or more episodes before quitting, that rose to 40.842.
- **The lists have no timestamps.** Leaving the target show out fixes one source of leakage, but someone's other entries could still come from after they dropped it.

## API

| Route | What it does |
| --- | --- |
| `GET /` | Opens the dashboard. |
| `GET /health` | Returns `{"status":"healthy"}`. |
| `GET /search_anime` | Searches by `q` and returns matches in `data`. |
| `POST /predict_user_anime` | Takes JSON with `anime_data` and an optional `mal_username` or `custom_user_features`. Returns the estimated episode, profile used, comparison chart data, and model metrics. |
| `GET /model_info` | Returns the saved model settings, features, and validation scores. |
| `GET /anime_details` | Looks up the synopsis, show details, and cast by `mal_id` or `title`. |
| `GET /episode_preview` | Looks up an `episode` by `kitsu_id` or `title`, or by `mal_id` when the local catalog has a match. |

## Rebuild and test

To retrain, put `anime_2020_corrected.csv` and `animelist.csv` in `data/raw/`. Run these from the repo root with the virtual environment active. On PowerShell you can also use `& '.\venv\Scripts\python.exe'` in place of `python`.

```bash
python -m src.data.prepare
python -m src.models.train
python -m src.models.train --ablation  # Optional extra-feature comparison
```

With both processed CSVs and the trained model in place, run `python -m pytest tests/`. The tests cover the Flask routes, failed profile lookups, feature calculations, and predictions from the saved model.
