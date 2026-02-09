import argparse
import os
import sys
from contextlib import contextmanager
from datetime import datetime

import yaml
from datasets import Dataset, DatasetDict
from datasets import load_from_disk
from sklearn.datasets import fetch_20newsgroups
from sklearn.model_selection import train_test_split

from src.featurizer.sentiment_analysis import Featurizer
from src.models.sentiment_analysis import SentimentAnalysisModels
from src.preprocessing.imdb_sentiment_analysis import Preprocessing_imdb

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="IMDB sentiment analysis pipeline")
    parser.add_argument(
        "--config",
        default="configs/config_sentiment.yaml",
        help="Path to sentiment config file.",
    )
    parser.add_argument(
        "--data",
        help="Dataset name (must exist under data.datasets in config).",
    )
    parser.add_argument(
        "--featurizer",
        help="Override featurizer name from config (e.g., tfidf_word).",
    )
    parser.add_argument(
        "--model",
        help="Run only a single model by name (must match config models.name).",
    )
    parser.add_argument(
        "--logfile",
        required=True,
        help="Log filename to write under experiments/ (appends if exists).",
    )
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def apply_overrides(config: dict, featurizer: str | None, model: str | None) -> dict:
    if featurizer:
        if "featurizer" in config:
            config.setdefault("featurizer", {})
            config["featurizer"]["name"] = featurizer
        else:
            config["featurizer_name"] = featurizer

    if model:
        models_cfg = config.get("models", []) or []
        selected = [m for m in models_cfg if m.get("name") == model]
        if not selected:
            raise ValueError(f"Model '{model}' not found in config.")
        config["models"] = selected

    return config


def resolve_featurizer_params(config: dict) -> tuple[str | None, dict]:
    featurizer_cfg = config.get("featurizer", {}) or {}
    featurizer_name = featurizer_cfg.get("name") or config.get("featurizer_name")
    featurizer_params = featurizer_cfg.get("params", {}) or {}
    featurizer_configs = featurizer_cfg.get("configs", {}) or {}
    if featurizer_name in featurizer_configs:
        featurizer_params = featurizer_configs.get(featurizer_name, {}) or {}
    return featurizer_name, featurizer_params


def build_active_config(config: dict, dataset_name: str | None) -> dict:
    featurizer_name, featurizer_params = resolve_featurizer_params(config)
    data_cfg = config.get("data", {}) or {}
    dataset_cfg = (data_cfg.get("datasets", {}) or {}).get(dataset_name or "", {}) or {}
    return {
        "data": {"name": dataset_name, **dataset_cfg},
        "featurizer": {"name": featurizer_name, "params": featurizer_params},
        "models": config.get("models", []),
    }


def log_header(log_file, args: argparse.Namespace, active_config: dict) -> None:
    log_file.write("=" * 80 + "\n")
    log_file.write(f"Run started: {datetime.now().isoformat(timespec='seconds')}\n")
    log_file.write(f"Config file: {args.config}\n")
    log_file.write(f"Dataset: {args.data}\n")
    log_file.write(f"CLI featurizer override: {args.featurizer}\n")
    log_file.write("\n")
    print("Active config:")
    print(yaml.safe_dump(active_config, sort_keys=False))


@contextmanager
def tee_output(path: str):
    class _Tee:
        def __init__(self, *streams):
            self._streams = streams

        def write(self, data):
            for stream in self._streams:
                stream.write(data)
                stream.flush()

        def flush(self):
            for stream in self._streams:
                stream.flush()

    with open(path, "a", encoding="utf-8") as log_file:
        original_out = sys.stdout
        original_err = sys.stderr
        sys.stdout = _Tee(original_out, log_file)
        sys.stderr = _Tee(original_err, log_file)
        try:
            yield log_file
        finally:
            sys.stdout = original_out
            sys.stderr = original_err


def main() -> None:
    args = parse_args()
    os.makedirs("experiments", exist_ok=True)
    log_path = os.path.join("experiments", args.logfile)

    with tee_output(log_path) as log_file:
        config_data = load_config(args.config)
        if not args.data:
            args.data = (config_data.get("data") or {}).get("default", "imdb")
        allowed_datasets = (config_data.get("data") or {}).get("datasets", {})
        if args.data not in allowed_datasets:
            raise ValueError(
                f"Unknown dataset '{args.data}'. Available: {', '.join(allowed_datasets.keys())}"
            )
        config_data = apply_overrides(config_data, args.featurizer, args.model)
        active_config = build_active_config(config_data, args.data)
        log_header(log_file, args, active_config)

        print("Hello from classical-nlp!")
        if args.data == "imdb":
            imdb_path = allowed_datasets.get("imdb", {}).get("path")
            if not imdb_path:
                raise ValueError("Missing path for imdb in config data.datasets.imdb.path")
            imdb_dataset = load_from_disk(imdb_path)
            preprocess_imdb = Preprocessing_imdb(imdb_dataset, val_size=0.2, random_state=2)
            cleaned_data = preprocess_imdb.run_pipeline()
        else:
            newsgroups = fetch_20newsgroups(subset="all", remove=())
            X = newsgroups.data
            y = newsgroups.target

            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y
            )
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp
            )

            cleaned_data = DatasetDict(
                {
                    "train": Dataset.from_dict({"text": X_train, "label": y_train}),
                    "validation": Dataset.from_dict({"text": X_val, "label": y_val}),
                    "test": Dataset.from_dict({"text": X_test, "label": y_test}),
                }
            )

        if args.data == "imdb":
            X_train = cleaned_data["train"]["text_cleaned"]
            X_val = cleaned_data["validation"]["text_cleaned"]
            X_test = cleaned_data["test"]["text_cleaned"]
        else:
            X_train = cleaned_data["train"]["text"]
            X_val = cleaned_data["validation"]["text"]
            X_test = cleaned_data["test"]["text"]

        featurizer_name, _ = resolve_featurizer_params(config_data)
        print(f"\n--------- Running {featurizer_name} featurizer--------------\n")
        featurizer = Featurizer()
        vectorizer, features = featurizer.run(config_data, X_train, X_val, X_test)
        splits = ["Train", "Val", "Test"]
        for i in range(len(features)):
            print(f"{splits[i]} features shape: {features[i].shape}")

        X_train_feat, X_val_feat, X_test_feat = features
        y_train = cleaned_data["train"]["label"]
        y_val = cleaned_data["validation"]["label"]
        y_test = cleaned_data["test"]["label"]

        model_name = args.model or (config_data.get("models") or [{}])[0].get("name", "model")
        if args.model:
            print(f"\n--------- Running {model_name} model--------------\n")
        else:
            print(f"\n--------- Running logistic_reg + linear_svc + nb + sgd + RF models--------------\n")

        model_runner = SentimentAnalysisModels(config_data)
        results = model_runner.run(
            X_train_feat,
            y_train,
            eval_sets={
                "validation": (X_val_feat, y_val),
                "test": (X_test_feat, y_test),
            },
        )

        print("\nModel results:")
        for result in results:
            print(
                f"[{result.name} | {result.split}] "
                f"acc={result.accuracy:.4f} "
                f"prec={result.precision:.4f} "
                f"rec={result.recall:.4f} "
                f"f1={result.f1:.4f}"
            )
    

if __name__ == "__main__":
    main()
