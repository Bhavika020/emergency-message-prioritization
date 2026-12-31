import pandas as pd
import pytest

from emergency_prioritizer.data_loader import load_dataset_splits, validate_frame


def test_validate_frame_maps_source_labels_and_missing_text() -> None:
    frame = pd.DataFrame(
        {
            "text": ["Need a boat", None],
            "humanitarian_category": ["requests_or_urgent_needs", "caution_and_advice"],
        }
    )

    normalized = validate_frame(frame, "train")

    assert normalized["text"].tolist() == ["Need a boat", ""]
    assert normalized["label"].tolist() == ["Rescue Request", "Not Relevant"]


def test_validate_frame_rejects_missing_columns() -> None:
    with pytest.raises(ValueError, match="missing required columns"):
        validate_frame(pd.DataFrame({"text": ["Help"]}), "train")


def test_validate_frame_rejects_unknown_or_missing_labels() -> None:
    with pytest.raises(ValueError, match="unsupported labels"):
        validate_frame(
            pd.DataFrame({"text": ["Help"], "humanitarian_category": ["unknown"]}),
            "train",
        )
    with pytest.raises(ValueError, match="missing labels"):
        validate_frame(
            pd.DataFrame({"text": ["Help"], "humanitarian_category": [None]}),
            "train",
        )


def test_load_local_csv_splits(tmp_path) -> None:
    frame = pd.DataFrame(
        {
            "text": ["Flooded road"],
            "humanitarian_category": ["infrastructure_and_utility_damage"],
        }
    )
    for name in ("train", "validation", "test"):
        frame.to_csv(tmp_path / f"{name}.csv", index=False)

    splits = load_dataset_splits("local", "unused", tmp_path)

    assert set(splits) == {"train", "validation", "test"}
    assert splits["test"].loc[0, "label"] == "Infrastructure Damage"


def test_load_local_csv_requires_all_splits(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="validation"):
        load_dataset_splits("local", "unused", tmp_path)
