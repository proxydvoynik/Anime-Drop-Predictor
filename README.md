# Anime Drop Predictor

Built by [@kaushikDacharya](https://github.com/kaushikDacharya) and [@proxydvoynik](https://github.com/proxydvoynik).

If you end up dropping an anime, how many episodes will you watch first? Pick a show and enter a public MyAnimeList (MAL) username or answer six questions about your viewing habits. The app estimates a stopping point based on recorded drops. It can't estimate the chance that you'll drop the show in the first place.

Flask (`api.py`) serves a three-column dashboard built with plain HTML, CSS, and JavaScript. Search uses a built-in title list, a local archive when available, and Kitsu. AniList supplies the show overview and cast, and Kitsu supplies the episode preview behind a spoiler blur. The app reads public MAL lists and tells you when it has to fall back to a baseline profile. You don't need API keys or a frontend build step.

## Run it locally

You'll need Python 3.14. From the repo root, create a virtual environment and install the requirements. They pin scikit-learn to `1.9.0`, the version we used to train the model.

**PowerShell**

```powershell
py -3.14 -m venv venv
& '.\venv\Scripts\python.exe' -m pip install -r requirements.txt
```

**Bash**

```bash
python3.14 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

On PowerShell, use `& '.\venv\Scripts\python.exe'` wherever the commands below say `python`.

### Option 1: Use the pre-trained model

The repo includes `models/drop_predictor.joblib`. For the histogram and offline archive search, download the two [raw CSVs](#where-the-data-comes-from) into `data/raw/`, then run:

```bash
python -m src.data.prepare
python api.py
```

Preparation builds `data/processed/training_v2.csv` for the histogram and `data/processed/cleaned_anime.csv` for offline archive search. The histogram uses title history when at least 15 viewers qualify, then falls back to a similar-length group or an all-length group. For a quick try, you can run `python api.py` directly and make predictions without the histogram or offline archive.

### Option 2: Build the model yourself

Download the same two raw CSVs into `data/raw/`. Prepare both processed CSVs, train and save a new `models/drop_predictor.joblib`, then start the app:

```bash
python -m src.data.prepare
python -m src.models.train
python api.py
```

With either option, open [http://127.0.0.1:5000](http://127.0.0.1:5000).

## Where the data comes from

Git ignores the raw and processed CSVs. Put both raw files in `data/raw/` before running preparation.

| File | Where to get it |
| --- | --- |
| `animelist.csv` | Download it from the [Anime Recommendation Database 2020 on Kaggle](https://www.kaggle.com/datasets/hernan4444/anime-recommendation-database-2020?select=animelist.csv). We used a snapshot with **1,048,575 interaction rows**. If your download has a different row count, the hashes will differ and the metrics may shift slightly. |
| `anime_2020_corrected.csv` | Download the CSV attached to the **GitHub Release for `v1.0.0`**. **https://github.com/proxydvoynik/Anime-Drop-Predictor/releases/tag/v1.0.0**. The file has **17,562 titles** and is **5,677,267 bytes** (about 5.41 MiB). It comes from the anime metadata in the [same Kaggle dataset](https://www.kaggle.com/datasets/hernan4444/anime-recommendation-database-2020?select=anime.csv), with missing episode counts patched using GPT. We didn't check every patched value against MAL or AniList. |

### How we cleaned it

We joined the viewing lists to the metadata by anime ID and kept TV entries marked as dropped. The target is the number of episodes watched before dropping.

| Step | Rows |
| --- | ---: |
| Drops across all formats | 40,305 |
| TV drops after excluding 3,088 non-TV drops | 37,217 |
| Removed because the viewer watched zero episodes | 6,353 |
| Set aside because watched episodes exceeded the series length | 5 |
| **Valid drops from 2,102 viewers and 2,655 titles** | **30,859** |

The corrected catalog has an episode count for every title. It still marks **5,141 scores** and **63 genre entries** as `Unknown`. The feature builder turns unknown scores into `NaN` and leaves the genre flags as `NaN` when it recognizes no genres. The model pipeline handles those missing values during preprocessing. [Data audit](reports/eda_summary.md)

To build a profile for each training row, we leave that row out and use the viewer's other TV entries. Otherwise, the episode we're trying to predict would feed into their average drop episode. Training and prediction use the same 32 features: score, episode count, release year, 22 genre flags, six viewer profile fields, and a flag for whether the show's length fits the viewer. User and anime IDs stay out of the model inputs. [Preparation code](src/data/prepare.py) · [Prediction code](src/models/predict.py)

## How well does it work?

We compared a median baseline, Ridge, Random Forest, Extra Trees, and several gradient boosting models. We ran five-fold `GroupKFold` twice, once holding out entire viewers and once holding out entire shows. **HistGB absolute**, a histogram gradient boosting model with absolute-error loss, had the lowest average MAE across the two runs. We then trained it on all 30,859 rows.

| Held out | Median baseline MAE | HistGB absolute MAE | HistGB absolute median error |
| --- | ---: | ---: | ---: |
| Viewers | 8.434 | 6.920 | 1.909 |
| Titles | 8.434 | 6.975 | 1.899 |

Errors are in episodes. In a permutation test on 3,000 rows from the first held-out title fold, shuffling episode count raised MAE by **5.256 episodes**, the largest increase of any input. On held-out titles, MAE rose from **2.045** for drops in episodes 1–3 to **40.842** for drops at episode 13 or later.

We tested six extra features on the same folds: `cour_count`, `is_long_running`, `log_episode_count`, `genre_count`, `score_missing_flag`, and `short_run_slow_start`. Counting genres helped on unseen viewers but hurt on unseen titles. None of the additions improved average MAE by at least 0.001 episodes without hurting either split, so we kept the original inputs. [Full results](reports/model_comparison.md) · [Model metadata](models/metadata.json)

## API

| Route | What it does |
| --- | --- |
| `GET /` | Opens the dashboard. |
| `GET /health` | Returns `{"status":"healthy"}`. |
| `GET /search_anime` | Searches by `q` and returns matches in `data`. |
| `POST /predict_user_anime` | Takes JSON with `anime_data` and optionally `mal_username` or `custom_user_features`. Returns the predicted episode, profile used, chart data, and model metrics. |
| `GET /model_info` | Returns model settings, features, and validation scores. |
| `GET /anime_details` | Looks up the synopsis, show details, and cast by `mal_id` or `title`. |
| `GET /episode_preview` | Looks up an `episode` by `kitsu_id` or `title`, or by `mal_id` when the local catalog has a match. |

Try a prediction with the server running. This example uses *Death Note* and changes one setting in the default viewer profile.

```python
import requests

response = requests.post(
    "http://127.0.0.1:5000/predict_user_anime",
    json={
        "anime_data": {
            "mal_id": 1535, "episodes": 37, "year": 2006, "score": 8.63,
            "genres": ["Mystery", "Supernatural"],
        },
        "custom_user_features": {"drops_slow_start": 1},
    },
)
response.raise_for_status()
print(response.json()["predicted_drop_episode"])
```

## Ablation and tests

With both processed CSVs and the model in place, run these from the repo root in the virtual environment:

```bash
python -m src.models.train --ablation
python -m pytest tests/
```

The optional ablation command checks that it can reproduce the saved benchmark before trying the extra features.

## Where it struggles

- **Who the estimate is for.** We train only on people who watched at least one episode and then marked a TV anime as dropped.
- **Timing.** The lists have no timestamps. Leaving the target row out prevents it from feeding into its own profile, but other entries and catalog scores can still reflect things that happened later. We also used the same folds to select the winner and report its scores.
- **Long shows and late drops.** Longer series give viewers a much wider range of possible stopping points. The held-out results show much larger errors for late drops.
- **Patched metadata.** GPT-filled episode counts can be wrong. We'd like to replace the patched CSV with a reproducible catalog built from AniList and Kitsu API lookups.
