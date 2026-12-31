"""Evaluate a saved classifier on the official held-out test split."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from emergency_prioritizer.data_loader import LABEL_ORDER, load_dataset_splits
from emergency_prioritizer.predict import load_model, predict_many
from emergency_prioritizer.utils import configure_logging, load_config

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def evaluate(
    config: dict[str, Any],
    project_root: Path = PROJECT_ROOT,
    model_path: str | Path | None = None,
) -> dict[str, Any]:
    """Evaluate the saved model and write JSON, CSV, and PNG reports."""
    dataset_config = config["dataset"]
    splits = load_dataset_splits(
        source=dataset_config["source"],
        dataset_id=dataset_config["dataset_id"],
        data_dir=project_root / dataset_config["data_dir"],
        text_column=dataset_config["text_column"],
        label_column=dataset_config["label_column"],
    )
    configured_model_path = model_path or config["artifacts"]["model_path"]
    configured_model_path = Path(configured_model_path).expanduser()
    artifact_path = (
        configured_model_path
        if configured_model_path.is_absolute()
        else project_root / configured_model_path
    )
    artifact = load_model(artifact_path)
    test_split = splits["test"]
    predictions = predict_many(test_split["text"].tolist(), artifact)
    report = classification_report(
        test_split["label"],
        predictions,
        labels=list(LABEL_ORDER),
        target_names=list(LABEL_ORDER),
        output_dict=True,
        zero_division=0,
    )
    matrix = confusion_matrix(test_split["label"], predictions, labels=list(LABEL_ORDER))

    output_dir = project_root / config["artifacts"]["evaluation_dir"]
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = output_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "test_classification_report.json").open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2)
    pd.DataFrame(matrix, index=LABEL_ORDER, columns=LABEL_ORDER).to_csv(
        output_dir / "test_confusion_matrix.csv", index_label="actual"
    )

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, cmap="YlGnBu")
    axis.set(
        xticks=range(len(LABEL_ORDER)),
        xticklabels=LABEL_ORDER,
        yticks=range(len(LABEL_ORDER)),
        yticklabels=LABEL_ORDER,
        xlabel="Predicted label",
        ylabel="True label",
        title="Held-out test confusion matrix",
    )
    plt.setp(axis.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor")
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            axis.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center")
    figure.colorbar(image, ax=axis, label="Message count")
    figure.tight_layout()
    figure.savefig(figure_dir / "test_confusion_matrix.png", dpi=160)
    plt.close(figure)

    LOGGER.info("Saved held-out test evaluation to %s", output_dir)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "config.yaml")
    parser.add_argument("--model-path", type=Path, help="Override the configured model artifact path")
    args = parser.parse_args()
    configure_logging()
    report = evaluate(load_config(args.config), model_path=args.model_path)
    LOGGER.info("Test accuracy: %.4f; macro F1: %.4f", report["accuracy"], report["macro avg"]["f1-score"])


if __name__ == "__main__":
    main()
