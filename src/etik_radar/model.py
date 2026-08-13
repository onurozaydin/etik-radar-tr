"""Training, inference and explanation for EtikRadar TR."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.linear_model import LogisticRegression

from .dataset import LABELS
from .privacy import detect_and_redact


@dataclass(frozen=True)
class RiskPrediction:
    label: str
    score: float
    detected: bool
    evidence: list[str]


@dataclass(frozen=True)
class AnalysisResult:
    redacted_text: str
    pii_entities: list[dict]
    risks: list[RiskPrediction]
    requires_human_review: bool
    disclaimer: str

    def to_dict(self) -> dict:
        return asdict(self)


def _labels_from_rows(rows: list[dict[str, str]]) -> list[list[str]]:
    return [[label for label in row["labels"].split("|") if label] for row in rows]


def _build_pipeline(random_state: int = 42) -> Pipeline:
    features = FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=12_000, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, max_features=12_000, sublinear_tf=True)),
        ]
    )
    classifier = OneVsRestClassifier(
        LogisticRegression(C=4.0, max_iter=1_500, class_weight="balanced", random_state=random_state)
    )
    return Pipeline([("features", features), ("classifier", classifier)])


class EtikRadarModel:
    def __init__(self, threshold: float | None = None, random_state: int = 42):
        self.threshold = threshold
        self.random_state = random_state
        self.labels = list(LABELS)
        self.mlb = MultiLabelBinarizer(classes=self.labels)
        self.pipeline = _build_pipeline(random_state)

    def train(self, rows: list[dict[str, str]]) -> dict[str, float | int]:
        texts = np.asarray([row["text"] for row in rows], dtype=object)
        groups = np.asarray([row["group_id"] for row in rows], dtype=object)
        y = self.mlb.fit_transform(_labels_from_rows(rows))

        outer_split = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=self.random_state)
        train_val_index, test_index = next(outer_split.split(texts, y, groups))
        inner_split = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=self.random_state + 1)
        inner_train, inner_val = next(
            inner_split.split(texts[train_val_index], y[train_val_index], groups[train_val_index])
        )
        train_index = train_val_index[inner_train]
        validation_index = train_val_index[inner_val]
        self.pipeline.fit(texts[train_index].tolist(), y[train_index])

        validation_probabilities = self.pipeline.predict_proba(texts[validation_index].tolist())
        if self.threshold is None:
            candidates = np.arange(0.15, 0.56, 0.025)
            self.threshold = float(
                max(
                    candidates,
                    key=lambda value: f1_score(
                        y[validation_index],
                        (validation_probabilities >= value).astype(int),
                        average="macro",
                        zero_division=0,
                    ),
                )
            )

        probabilities = self.pipeline.predict_proba(texts[test_index].tolist())
        predictions = (probabilities >= self.threshold).astype(int)
        metrics = {
            "dataset_samples": int(len(rows)),
            "unique_groups": int(len(set(groups))),
            "train_samples": int(len(train_index)),
            "validation_samples": int(len(validation_index)),
            "test_samples": int(len(test_index)),
            "micro_f1": round(float(f1_score(y[test_index], predictions, average="micro", zero_division=0)), 4),
            "macro_f1": round(float(f1_score(y[test_index], predictions, average="macro", zero_division=0)), 4),
            "micro_precision": round(float(precision_score(y[test_index], predictions, average="micro", zero_division=0)), 4),
            "micro_recall": round(float(recall_score(y[test_index], predictions, average="micro", zero_division=0)), 4),
            "subset_accuracy": round(float(accuracy_score(y[test_index], predictions)), 4),
            "threshold": round(float(self.threshold), 2),
            "split_strategy": "grouped_train_validation_test",
        }
        # Hold-out metrics are computed before this final fit. The saved model then
        # learns from every available demo sample for more useful local inference.
        self.pipeline.fit(texts.tolist(), y)
        metrics["refit_samples"] = int(len(rows))
        return metrics

    def predict(self, text: str) -> AnalysisResult:
        redacted, pii = detect_and_redact(text)
        sensitive_pii = any(item.category in {"email", "phone", "ipv4", "id_number"} for item in pii)
        probabilities = self.pipeline.predict_proba([redacted])[0]
        risks: list[RiskPrediction] = []
        for index, label in enumerate(self.labels):
            score = float(probabilities[index])
            if label == "privacy" and sensitive_pii:
                score = max(score, 0.95)
            risks.append(
                RiskPrediction(
                    label=label,
                    score=round(score, 4),
                    detected=score >= self.threshold,
                    evidence=self._explain(redacted, index),
                )
            )
        review = any(risk.detected for risk in risks) or sensitive_pii
        return AnalysisResult(
            redacted_text=redacted,
            pii_entities=[item.to_dict() for item in pii],
            risks=risks,
            requires_human_review=review,
            disclaimer="Eğitim amaçlı karar destek çıktısıdır; nihai değerlendirme insan tarafından yapılmalıdır.",
        )

    def _explain(self, text: str, label_index: int, top_k: int = 5) -> list[str]:
        features = self.pipeline.named_steps["features"]
        classifier = self.pipeline.named_steps["classifier"]
        vector = features.transform([text])
        names = features.get_feature_names_out()
        weights = classifier.estimators_[label_index].coef_[0]
        contributions = vector.multiply(weights).toarray()[0]
        positive = np.asarray(
            [index for index in np.where(contributions > 0)[0] if str(names[index]).startswith("word__")],
            dtype=int,
        )
        ranked = positive[np.argsort(contributions[positive])[::-1]][:top_k]
        return [str(names[index]).split("__", 1)[-1] for index in ranked]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: Path) -> "EtikRadarModel":
        return joblib.load(path)
