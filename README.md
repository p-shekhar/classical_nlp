# Classical NLP

This project provides a classical (non‑deep‑learning) NLP pipeline for sentiment/text classification. It supports **two datasets**: IMDB and 20 Newsgroups. It includes:

- data download helpers
- preprocessing (cleaning, normalization, tokenization)
- configurable featurization (BoW, TF‑IDF word/char, Hashing)
- configurable model training and evaluation (multiple sklearn models)
- experiment logging with full stdout/stderr capture

---

## Project Layout

- `main.py`  
  End‑to‑end run: preprocess → featurize → train/evaluate models → log output
- `configs/config_sentiment.yaml`  
  Featurizer + model configuration
- `src/preprocessing/imdb_sentiment_analysis.py`  
  IMDB preprocessing pipeline
- `src/featurizer/sentiment_analysis.py`  
  Featurizer registry and config‑driven dispatch
- `src/models/sentiment_analysis.py`  
  Model registry and config‑driven training/evaluation
- `scripts/download_sentiment_data.py`  
  Download datasets (IMDB + 20 Newsgroups)
- `experiments/`  
  Run logs (appended per run)

---

## Setup

This repo uses `uv` with Python 3.12 (see `pyproject.toml`).

```bash
uv venv
uv pip install -r pyproject.toml
```

If you prefer regular `pip`, install the dependencies listed in `pyproject.toml`.

---

## Download Data

IMDB is fetched from Hugging Face and saved to disk in HF format. 20 Newsgroups is fetched via scikit‑learn (no local path required).

```bash
uv run python scripts/download_sentiment_data.py \
  --dataset imdb \
  --output /home/shekharp/Documents/classical_nlp_pytorch/data/raw
```

This creates:
```
/home/shekharp/Documents/classical_nlp_pytorch/data/raw/imdb
```

For 20 Newsgroups (optional download script — also available via sklearn on the fly):

```bash
uv run python scripts/download_sentiment_data.py \
  --dataset 20newsgroups \
  --output /home/shekharp/Documents/classical_nlp_pytorch/data/raw
```

---


## Configuration

All featurizer, model, and dataset settings live in:

```
configs/config_sentiment.yaml
```

### Featurizers

The config includes **all four featurizers** under `featurizer.configs`.  
Only the featurizer named in `featurizer.name` (or overridden via CLI) is used.

Example:

```yaml
featurizer:
  name: tfidf_word
  params:
    ngram_range: [1, 2]
    min_df: 5
    max_df: 0.8
    sublinear_tf: true
  configs:
    tfidf_word:
      ngram_range: [1, 2]
      min_df: 5
      max_df: 0.8
      sublinear_tf: true
    tfidf_character:
      ngram_range: [3, 5]
      min_df: 5
      max_df: 0.8
      sublinear_tf: true
    bow_features:
      ngram_range: [1, 2]
      min_df: 5
      max_df: 0.8
    hashing:
      n_features: 1048576
      alternate_sign: false
      ngram_range: [1, 2]
      norm: l2
```

### Models

Models are configured under `models` as a list. Each entry includes:

- `name`: how you refer to it in the CLI (`--model`)
- `class`: sklearn class name
- `params`: hyperparameters

Example:

```yaml
models:
  - name: log_reg
    class: LogisticRegression
    params:
      max_iter: 2000
      random_state: 42
  - name: random_forest
    class: RandomForestClassifier
    params:
      n_estimators: 200
      random_state: 42
```

Supported model names (for `--model`):
- `log_reg`
- `linear_svc`
- `multinomial_nb`
- `sgd_classifier`
- `random_forest`

---

## Run the Pipeline

Basic run (default dataset from config, config default featurizer + all models):

```bash
uv run python main.py --config configs/config_sentiment.yaml --logfile run_001.log
```

Run with a dataset + featurizer override:

```bash
uv run python main.py --data 20newsgroups --featurizer tfidf_character --logfile run_002.log
```

Run with a single model:

```bash
uv run python main.py --featurizer tfidf_word --model random_forest --logfile run_003.log
```

---

## Logging

Every run appends to a logfile in `experiments/`.

What gets logged:
- run header (timestamp, config path, CLI override)
- active config used in the run
- **all stdout/stderr output during the run**

This makes the log file a faithful record of what happened, including preprocessing steps and model metrics.

---

## Outputs

During each run you’ll see:

- preprocessing step markers
- feature matrix shapes for train/val/test
- model metrics for each evaluation split

Example output excerpt:

```
--------- Running tfidf_word featurizer--------------
Train features shape: (20000, 100000)
Val features shape: (5000, 100000)
Test features shape: (25000, 100000)

--------- Running random_forest model--------------
[random_forest | validation] acc=0.84 prec=0.83 rec=0.85 f1=0.84
```

---

## Notes

- Progress bars from Hugging Face datasets are disabled to keep logs clean.
- `Featurizer.run()` dispatches based on config and automatically selects params
  from `featurizer.configs.<name>` if present.
- `SentimentAnalysisModels` reads model definitions directly from the config.

---

## Next Steps (Optional)

If you want to extend this:
- add more featurizers (e.g., BM25)
- add model calibration or cross‑validation
- log results as JSON/CSV for easier experiment tracking
### Datasets

Datasets are defined under `data.datasets`. The CLI `--data` argument must match one of these keys.

Example:

```yaml
data:
  default: imdb
  datasets:
    imdb:
      path: /home/shekharp/Documents/classical_nlp_pytorch/data/raw/imdb
    20newsgroups:
      path: null
```

Notes:
- `imdb` uses the local `path`.
- `20newsgroups` is loaded via `fetch_20newsgroups`, so `path` is `null`.

In case of questions/comments/suggestions please drop me an email at: shekharp.erau@gmail.com
