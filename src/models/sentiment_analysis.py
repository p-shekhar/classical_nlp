from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Tuple, Union

import numpy as np
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC


@dataclass
class ModelResult:
    name: str
    split: str
    accuracy: float
    precision: float
    recall: float
    f1: float


class SentimentAnalysisModels:
    MODEL_REGISTRY = {
        "LogisticRegression": LogisticRegression,
        "LinearSVC": LinearSVC,
        "MultinomialNB": MultinomialNB,
        "SGDClassifier": SGDClassifier,
        "RandomForestClassifier": RandomForestClassifier,
    }

    def __init__(self, config: Union[str, Dict[str, Any]]) -> None:
        self.config = self._load_config(config)
        self.models: Dict[str, Any] = self._build_models()
        self.results: List[ModelResult] = []

    def _load_config(self, config: Union[str, Dict[str, Any]]) -> Dict[str, Any]:
        if isinstance(config, str):
            with open(config, "r", encoding="utf-8") as handle:
                return yaml.safe_load(handle) or {}
        return config or {}

    def _build_models(self) -> Dict[str, Any]:
        models_cfg = self.config.get("models", []) or []
        if not models_cfg:
            raise ValueError("No models defined in config under 'models'.")

        models: Dict[str, Any] = {}
        for model_cfg in models_cfg:
            class_name = model_cfg.get("class")
            if class_name not in self.MODEL_REGISTRY:
                raise ValueError(f"Unknown model class: {class_name}")
            model_name = model_cfg.get("name", class_name)
            params = model_cfg.get("params", {}) or {}
            model_class = self.MODEL_REGISTRY[class_name]
            models[model_name] = model_class(**params)
        return models

    def _score(self, y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
        unique_labels = np.unique(np.concatenate([y_true, y_pred]))
        average = "binary" if len(unique_labels) <= 2 else "weighted"
        return {
            "accuracy": float(accuracy_score(y_true, y_pred)),
            "precision": float(precision_score(y_true, y_pred, zero_division=0, average=average)),
            "recall": float(recall_score(y_true, y_pred, zero_division=0, average=average)),
            "f1": float(f1_score(y_true, y_pred, zero_division=0, average=average)),
        }

    def run(
        self,
        X_train,
        y_train,
        eval_sets: Mapping[str, Tuple[Any, Any]],
    ) -> List[ModelResult]:
        self.results = []
        for name, model in self.models.items():
            model.fit(X_train, y_train)
            for split, (X_eval, y_eval) in eval_sets.items():
                y_pred = model.predict(X_eval)
                scores = self._score(np.asarray(y_eval), y_pred)
                self.results.append(
                    ModelResult(
                        name=name,
                        split=split,
                        accuracy=scores["accuracy"],
                        precision=scores["precision"],
                        recall=scores["recall"],
                        f1=scores["f1"],
                    )
                )
        return self.results
