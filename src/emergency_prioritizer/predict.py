"""Load a trained artifact and classify an emergency message."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib

from emergency_prioritizer.preprocessing import clean_text
from emergency_prioritizer.utils import configure_logging, load_config

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def load_model(model_path: str | Path) -> dict[str, Any]:
    """Load and validate a serialized project model artifact."""
    path = Path(model_path).expanduser()
    if path.is_dir():
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as error:
            raise RuntimeError(
                "Loading a transformer artifact requires the 'transformer' optional dependencies."
            ) from error
        labels_path = path / "labels.json"
        if not labels_path.is_file():
            raise ValueError(f"Transformer artifact is missing its labels file: {labels_path}")
        with labels_path.open(encoding="utf-8") as labels_file:
            metadata = json.load(labels_file)
        if not isinstance(metadata, dict) or "labels" not in metadata:
            raise ValueError(f"Transformer artifact has invalid label metadata: {labels_path}")
        model = AutoModelForSequenceClassification.from_pretrained(path)
        model.to(torch.device("cpu"))
        model.eval()
        return {
            "transformer_model": model,
            "tokenizer": AutoTokenizer.from_pretrained(path),
            "labels": metadata["labels"],
            "max_length": metadata["max_length"],
        }
    if not path.is_file():
        raise FileNotFoundError(f"Model artifact not found: {path}. Run the training command first.")
    try:
        artifact = joblib.load(path)
    except (OSError, ValueError, EOFError) as error:
        raise RuntimeError(f"Could not load model artifact at {path}: {error}") from error
    if not isinstance(artifact, dict) or "model" not in artifact or "labels" not in artifact:
        raise ValueError(f"Model artifact has an unsupported format: {path}")
    return artifact


def predict_message(message: str, artifact: dict[str, Any]) -> dict[str, Any]:
    """Return a category and optional model probability estimates."""
    if not isinstance(message, str):
        raise TypeError("Message must be a string.")
    if not message.strip():
        raise ValueError("Message must contain non-whitespace text.")

    if "transformer_model" in artifact:
        import torch

        model = artifact["transformer_model"]
        inputs = artifact["tokenizer"](
            clean_text(message),
            return_tensors="pt",
            truncation=True,
            max_length=artifact["max_length"],
        )
        with torch.inference_mode():
            predicted_id = int(model(**inputs).logits.argmax(dim=-1).item())
        category = str(artifact["labels"][predicted_id])
        return {"category": category, "probabilities": None}

    model = artifact["model"]
    category = str(model.predict([message])[0])
    result: dict[str, Any] = {"category": category, "probabilities": None}
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba([message])[0]
        result["probabilities"] = {
            str(label): float(score)
            for label, score in zip(model.classes_, probabilities)
        }
    return result


def predict_many(messages: list[str], artifact: dict[str, Any]) -> list[str]:
    """Predict categories for a batch using either supported model type."""
    if "transformer_model" not in artifact:
        return [str(label) for label in artifact["model"].predict(messages)]
    if any(not isinstance(message, str) for message in messages):
        raise TypeError("Every message must be a string.")
    import torch

    inputs = artifact["tokenizer"](
        [clean_text(message) for message in messages],
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=artifact["max_length"],
    )
    with torch.inference_mode():
        predicted_ids = artifact["transformer_model"](**inputs).logits.argmax(dim=-1).tolist()
    return [str(artifact["labels"][predicted_id]) for predicted_id in predicted_ids]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--message", required=True, help="Emergency-related message to classify")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "config.yaml")
    parser.add_argument("--model-path", type=Path, help="Override the configured model artifact path")
    args = parser.parse_args()
    configure_logging()
    config = load_config(args.config)
    configured_path = args.model_path or Path(config["artifacts"]["model_path"])
    model_path = configured_path if configured_path.is_absolute() else PROJECT_ROOT / configured_path
    artifact = load_model(model_path)
    print(json.dumps(predict_message(args.message, artifact), indent=2))


if __name__ == "__main__":
    main()
