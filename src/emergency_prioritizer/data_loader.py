"""Dataset loading and schema validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

LABEL_MAPPING = {
    "caution_and_advice": "Not Relevant",
    "displaced_people_and_evacuations": "Not Relevant",
    "infrastructure_and_utility_damage": "Infrastructure Damage",
    "injured_or_dead_people": "Casualties",
    "missing_or_found_people": "Rescue Request",
    "not_humanitarian": "Not Relevant",
    "other_relevant_information": "Not Relevant",
    "requests_or_urgent_needs": "Rescue Request",
    "rescue_volunteering_or_donation_effort": "Rescue Request",
    "sympathy_and_support": "Not Relevant",
}
LABEL_ORDER = (
    "Rescue Request",
    "Infrastructure Damage",
    "Casualties",
    "Not Relevant",
)
SPLIT_NAMES = ("train", "validation", "test")


def validate_frame(
    frame: pd.DataFrame,
    split_name: str,
    text_column: str = "text",
    label_column: str = "humanitarian_category",
) -> pd.DataFrame:
    """Validate a split and return canonical text/label columns."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"The {split_name!r} split must be a pandas DataFrame.")

    missing_columns = {text_column, label_column}.difference(frame.columns)
    if missing_columns:
        missing = ", ".join(sorted(missing_columns))
        raise ValueError(f"The {split_name!r} split is missing required columns: {missing}.")
    if frame.empty:
        raise ValueError(f"The {split_name!r} split is empty.")
    if frame[label_column].isna().any():
        raise ValueError(f"The {split_name!r} split contains missing labels.")

    labels = frame[label_column].astype(str).str.strip()
    mapped_labels = labels.map(LABEL_MAPPING)
    already_mapped = labels.isin(LABEL_ORDER)
    mapped_labels = mapped_labels.where(~already_mapped, labels)
    unknown_labels = sorted(labels[mapped_labels.isna()].unique().tolist())
    if unknown_labels:
        raise ValueError(
            f"The {split_name!r} split contains unsupported labels: {unknown_labels}."
        )

    texts = frame[text_column].where(frame[text_column].notna(), "")
    result = pd.DataFrame({"text": texts, "label": mapped_labels})
    result["text"] = result["text"].map(lambda value: value if isinstance(value, str) else str(value))
    return result.reset_index(drop=True)


def validate_splits(splits: dict[str, Any], **columns: str) -> dict[str, pd.DataFrame]:
    """Require and validate the official train, validation, and test splits."""
    missing_splits = set(SPLIT_NAMES).difference(splits)
    if missing_splits:
        missing = ", ".join(sorted(missing_splits))
        raise ValueError(f"Dataset is missing required splits: {missing}.")
    return {
        split_name: validate_frame(splits[split_name], split_name, **columns)
        for split_name in SPLIT_NAMES
    }


def load_dataset_splits(
    source: str,
    dataset_id: str,
    data_dir: str | Path,
    text_column: str = "text",
    label_column: str = "humanitarian_category",
) -> dict[str, pd.DataFrame]:
    """Load HumAID splits from Hugging Face or local CSV files."""
    if source == "huggingface":
        try:
            from datasets import load_dataset
        except ImportError as error:
            raise RuntimeError(
                "Hugging Face loading requires the 'datasets' package. Install project dependencies."
            ) from error
        loaded = load_dataset(dataset_id)
        raw_splits = {name: pd.DataFrame(loaded[name]) for name in loaded}
    elif source == "local":
        directory = Path(data_dir).expanduser()
        raw_splits = {}
        for name in SPLIT_NAMES:
            path = directory / f"{name}.csv"
            if not path.is_file():
                raise FileNotFoundError(
                    f"Local {name!r} data not found at {path}. Expected train.csv, validation.csv, and test.csv."
                )
            raw_splits[name] = pd.read_csv(path)
    else:
        raise ValueError("Dataset source must be either 'huggingface' or 'local'.")

    return validate_splits(
        raw_splits,
        text_column=text_column,
        label_column=label_column,
    )
