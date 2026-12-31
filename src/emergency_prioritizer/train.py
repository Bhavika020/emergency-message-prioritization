"""Train and select TF-IDF baseline classifiers."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
from sklearn.metrics import classification_report

from emergency_prioritizer.data_loader import LABEL_ORDER, load_dataset_splits
from emergency_prioritizer.features import build_pipeline
from emergency_prioritizer.utils import configure_logging, load_config, set_random_seed

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def train(config: dict[str, Any], project_root: Path = PROJECT_ROOT) -> Path:
    """Fit candidates on training data, select by validation macro F1, and save."""
    set_random_seed(int(config["seed"]))
    dataset_config = config["dataset"]
    splits = load_dataset_splits(
        source=dataset_config["source"],
        dataset_id=dataset_config["dataset_id"],
        data_dir=project_root / dataset_config["data_dir"],
        text_column=dataset_config["text_column"],
        label_column=dataset_config["label_column"],
    )
    train_split = splits["train"]
    validation_split = splits["validation"]
    candidates = config["training"]["candidates"]
    results: list[dict[str, Any]] = []
    fitted_models = {}

    for model_name in candidates:
        model = build_pipeline(model_name, config)
        model.fit(train_split["text"], train_split["label"])
        predictions = model.predict(validation_split["text"])
        report = classification_report(
            validation_split["label"],
            predictions,
            labels=list(LABEL_ORDER),
            target_names=list(LABEL_ORDER),
            output_dict=True,
            zero_division=0,
        )
        results.append(
            {
                "model": model_name,
                "accuracy": report["accuracy"],
                "macro_f1": report["macro avg"]["f1-score"],
                "weighted_f1": report["weighted avg"]["f1-score"],
            }
        )
        fitted_models[model_name] = model
        LOGGER.info("%s validation macro F1: %.4f", model_name, results[-1]["macro_f1"])

    best = max(results, key=lambda result: result["macro_f1"])
    artifact = {
        "model": fitted_models[best["model"]],
        "model_name": best["model"],
        "labels": list(LABEL_ORDER),
    }
    artifact_path = project_root / config["artifacts"]["model_path"]
    artifact_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, artifact_path)

    report_path = project_root / config["artifacts"]["validation_report"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with report_path.open("w", encoding="utf-8") as report_file:
        json.dump({"selected_model": best["model"], "candidates": results}, report_file, indent=2)

    LOGGER.info("Selected %s; saved model to %s", best["model"], artifact_path)
    return artifact_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "config.yaml")
    args = parser.parse_args()
    configure_logging()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
