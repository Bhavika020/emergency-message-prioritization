import pandas as pd

from emergency_prioritizer.data_loader import LABEL_ORDER
from emergency_prioritizer.evaluate import evaluate
from emergency_prioritizer.predict import load_model, predict_message
from emergency_prioritizer.train import train

MESSAGES = [
    ("Need a rescue boat immediately", "requests_or_urgent_needs"),
    ("Trapped family asks for rescue", "missing_or_found_people"),
    ("Bridge and road collapsed", "infrastructure_and_utility_damage"),
    ("Power line and bridge damaged", "infrastructure_and_utility_damage"),
    ("Several people injured in crash", "injured_or_dead_people"),
    ("Casualties reported after the storm", "injured_or_dead_people"),
    ("Beautiful weather in the city", "not_humanitarian"),
    ("Watching a film at home", "not_humanitarian"),
]


def test_train_evaluate_and_predict_with_local_fixture(tmp_path) -> None:
    data_dir = tmp_path / "data" / "raw"
    data_dir.mkdir(parents=True)
    for split_name in ("train", "validation", "test"):
        pd.DataFrame(MESSAGES).rename(
            columns={0: "text", 1: "humanitarian_category"}
        ).to_csv(data_dir / f"{split_name}.csv", index=False)

    config = {
        "seed": 17,
        "dataset": {
            "source": "local",
            "dataset_id": "unused",
            "data_dir": "data/raw",
            "text_column": "text",
            "label_column": "humanitarian_category",
        },
        "features": {"ngram_range": [1, 2], "min_df": 1, "max_df": 1.0},
        "models": {"logistic_regression": {"max_iter": 500, "class_weight": "balanced"}},
        "training": {"candidates": ["logistic_regression"]},
        "artifacts": {
            "model_path": "models/test_model.joblib",
            "validation_report": "reports/validation.json",
            "evaluation_dir": "reports",
        },
    }

    model_path = train(config, tmp_path)
    report = evaluate(config, tmp_path)
    prediction = predict_message(
        "Need rescue help", load_model(model_path)
    )

    assert model_path.is_file()
    assert report["accuracy"] >= 0.0
    assert set(prediction) == {"category", "probabilities"}
    assert prediction["category"] in LABEL_ORDER
    assert (tmp_path / "reports" / "test_classification_report.json").is_file()
    assert (tmp_path / "reports" / "test_confusion_matrix.csv").is_file()
    assert (tmp_path / "reports" / "figures" / "test_confusion_matrix.png").is_file()
