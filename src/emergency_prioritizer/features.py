"""TF-IDF feature extraction and baseline classifier construction."""

from __future__ import annotations

from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from emergency_prioritizer.preprocessing import clean_text


def build_pipeline(model_name: str, config: dict[str, Any]) -> Pipeline:
    """Build a text pipeline for one supported classical baseline."""
    feature_config = config["features"]
    model_config = config["models"][model_name]
    vectorizer = TfidfVectorizer(
        preprocessor=clean_text,
        ngram_range=tuple(feature_config["ngram_range"]),
        min_df=feature_config["min_df"],
        max_df=feature_config["max_df"],
        strip_accents="unicode",
        sublinear_tf=True,
    )

    if model_name == "logistic_regression":
        classifier = LogisticRegression(
            max_iter=model_config["max_iter"],
            class_weight=model_config["class_weight"],
            solver="lbfgs",
            random_state=config["seed"],
        )
    elif model_name == "linear_svc":
        classifier = LinearSVC(
            class_weight=model_config["class_weight"],
            random_state=int(config["seed"]),
        )
    else:
        raise ValueError(f"Unsupported baseline model: {model_name!r}.")

    return Pipeline([("tfidf", vectorizer), ("classifier", classifier)])
