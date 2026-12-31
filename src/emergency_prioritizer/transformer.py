"""Optional RoBERTa fine-tuning experiment from the original notebook."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix

from emergency_prioritizer.data_loader import LABEL_ORDER, load_dataset_splits
from emergency_prioritizer.preprocessing import clean_text
from emergency_prioritizer.utils import configure_logging, load_config, set_random_seed

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def train_transformer(
    config: dict[str, Any],
    project_root: Path = PROJECT_ROOT,
) -> Path:
    """Fine-tune configured RoBERTa model and write its held-out test report.

    The optional Transformers and PyTorch packages are imported only when this
    experiment is run. Model weights are downloaded by Hugging Face on demand.
    """
    try:
        import torch
        from datasets import Dataset
        from torch.nn import functional
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            EarlyStoppingCallback,
            Trainer,
            TrainingArguments,
        )
    except ImportError as error:
        raise RuntimeError(
            "RoBERTa training requires the 'transformer' optional dependencies. "
            "Install with: pip install -e '.[transformer]'"
        ) from error

    set_random_seed(int(config["seed"]))
    torch.manual_seed(int(config["seed"]))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(config["seed"]))
    dataset_config = config["dataset"]
    splits = load_dataset_splits(
        source=dataset_config["source"],
        dataset_id=dataset_config["dataset_id"],
        data_dir=project_root / dataset_config["data_dir"],
        text_column=dataset_config["text_column"],
        label_column=dataset_config["label_column"],
    )
    labels_to_ids = {label: index for index, label in enumerate(LABEL_ORDER)}
    train_labels = splits["train"]["label"].map(labels_to_ids)
    class_counts = train_labels.value_counts().reindex(range(len(LABEL_ORDER)), fill_value=0)
    if (class_counts == 0).any():
        raise ValueError("Every configured target category must occur in the training split.")
    class_weights = torch.tensor(
        len(train_labels) / (len(LABEL_ORDER) * class_counts.to_numpy()),
        dtype=torch.float,
    )

    transformer_config = config["transformer"]
    model_name = transformer_config["model_name"]
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def make_dataset(split_name: str) -> Dataset:
        frame = splits[split_name]
        return Dataset.from_dict(
            {
                "text": [clean_text(text) for text in frame["text"]],
                "labels": [labels_to_ids[label] for label in frame["label"]],
            }
        )

    training_dataset = make_dataset("train")
    validation_dataset = make_dataset("validation")
    test_dataset = make_dataset("test")

    def tokenize_batch(batch: dict[str, list[str]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=transformer_config["max_length"],
        )

    training_dataset = training_dataset.map(tokenize_batch, batched=True, remove_columns=["text"])
    validation_dataset = validation_dataset.map(tokenize_batch, batched=True, remove_columns=["text"])
    test_dataset = test_dataset.map(tokenize_batch, batched=True, remove_columns=["text"])
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=len(LABEL_ORDER),
        id2label=dict(enumerate(LABEL_ORDER)),
        label2id=labels_to_ids,
    )

    class WeightedTrainer(Trainer):
        def compute_loss(
            self,
            model: Any,
            inputs: dict[str, Any],
            return_outputs: bool = False,
            num_items_in_batch: int | None = None,
        ) -> Any:
            labels = inputs["labels"]
            model_inputs = {key: value for key, value in inputs.items() if key != "labels"}
            outputs = model(**model_inputs)
            loss = functional.cross_entropy(
                outputs.logits,
                labels,
                weight=class_weights.to(outputs.logits.device),
            )
            return (loss, outputs) if return_outputs else loss

    def compute_metrics(evaluation: Any) -> dict[str, float]:
        true_ids = evaluation.label_ids
        predicted_ids = np.argmax(evaluation.predictions, axis=-1)
        report = classification_report(
            true_ids,
            predicted_ids,
            labels=list(range(len(LABEL_ORDER))),
            target_names=list(LABEL_ORDER),
            output_dict=True,
            zero_division=0,
        )
        return {
            "accuracy": report["accuracy"],
            "macro_f1": report["macro avg"]["f1-score"],
        }

    model_dir = project_root / config["artifacts"]["transformer_model_dir"]
    training_args = TrainingArguments(
        output_dir=str(model_dir / "checkpoints"),
        eval_strategy="epoch",
        save_strategy="epoch",
        learning_rate=transformer_config["learning_rate"],
        per_device_train_batch_size=transformer_config["batch_size"],
        per_device_eval_batch_size=transformer_config["batch_size"],
        num_train_epochs=transformer_config["epochs"],
        seed=int(config["seed"]),
        data_seed=int(config["seed"]),
        weight_decay=transformer_config["weight_decay"],
        warmup_ratio=transformer_config["warmup_ratio"],
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=transformer_config["logging_steps"],
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        report_to="none",
    )
    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=training_dataset,
        eval_dataset=validation_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    trainer.train()
    trainer.save_model(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))
    with (model_dir / "labels.json").open("w", encoding="utf-8") as labels_file:
        json.dump(
            {
                "labels": list(LABEL_ORDER),
                "max_length": transformer_config["max_length"],
            },
            labels_file,
            indent=2,
        )

    test_predictions = trainer.predict(test_dataset)
    predicted_ids = np.argmax(test_predictions.predictions, axis=-1)
    report = classification_report(
        test_predictions.label_ids,
        predicted_ids,
        labels=list(range(len(LABEL_ORDER))),
        target_names=list(LABEL_ORDER),
        output_dict=True,
        zero_division=0,
    )
    evaluation_dir = project_root / config["artifacts"]["evaluation_dir"]
    evaluation_dir.mkdir(parents=True, exist_ok=True)
    with (evaluation_dir / "transformer_test_report.json").open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2)
    matrix = confusion_matrix(
        test_predictions.label_ids,
        predicted_ids,
        labels=list(range(len(LABEL_ORDER))),
    )
    pd.DataFrame(matrix, index=LABEL_ORDER, columns=LABEL_ORDER).to_csv(
        evaluation_dir / "transformer_test_confusion_matrix.csv",
        index_label="actual",
    )
    LOGGER.info("Saved RoBERTa model and test report under %s", model_dir)
    return model_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "config.yaml")
    args = parser.parse_args()
    configure_logging()
    train_transformer(load_config(args.config))


if __name__ == "__main__":
    main()
