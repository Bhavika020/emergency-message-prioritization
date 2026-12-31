import joblib
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from emergency_prioritizer.data_loader import LABEL_ORDER
from emergency_prioritizer.predict import load_model, predict_message
from emergency_prioritizer.preprocessing import clean_text


@pytest.fixture
def training_examples():
    texts = [
        "Need rescue boat immediately",
        "People trapped need rescue",
        "Bridge road collapsed damage",
        "Power lines and bridge damaged",
        "Several injured people casualties",
        "People are hurt after the crash",
        "Beautiful weather today unrelated",
        "Watching a movie at home tonight",
    ]
    labels = [
        LABEL_ORDER[0],
        LABEL_ORDER[0],
        LABEL_ORDER[1],
        LABEL_ORDER[1],
        LABEL_ORDER[2],
        LABEL_ORDER[2],
        LABEL_ORDER[3],
        LABEL_ORDER[3],
    ]
    return texts, labels


def make_pipeline(classifier):
    return Pipeline(
        [
            ("tfidf", TfidfVectorizer(preprocessor=clean_text, ngram_range=(1, 2))),
            ("classifier", classifier),
        ]
    )


def test_prediction_artifact_output_and_probability_support(tmp_path, training_examples) -> None:
    texts, labels = training_examples
    model = make_pipeline(LogisticRegression(max_iter=500, class_weight="balanced"))
    model.fit(texts, labels)
    artifact_path = tmp_path / "model.joblib"
    joblib.dump({"model": model, "labels": list(LABEL_ORDER)}, artifact_path)

    result = predict_message("Need help rescuing people", load_model(artifact_path))

    assert result["category"] in LABEL_ORDER
    assert set(result) == {"category", "probabilities"}
    assert set(result["probabilities"]) == set(LABEL_ORDER)
    assert sum(result["probabilities"].values()) == pytest.approx(1.0)


def test_linear_svc_does_not_claim_probability_scores(training_examples) -> None:
    texts, labels = training_examples
    model = make_pipeline(LinearSVC())
    model.fit(texts, labels)

    result = predict_message("Road and bridge damaged", {"model": model, "labels": list(LABEL_ORDER)})

    assert result["category"] in LABEL_ORDER
    assert result["probabilities"] is None


def test_prediction_rejects_empty_or_non_string_messages(training_examples) -> None:
    texts, labels = training_examples
    model = make_pipeline(LogisticRegression(max_iter=500))
    model.fit(texts, labels)
    artifact = {"model": model, "labels": list(LABEL_ORDER)}

    with pytest.raises(ValueError, match="non-whitespace"):
        predict_message("  ", artifact)
    with pytest.raises(TypeError, match="string"):
        predict_message(None, artifact)


def test_missing_model_artifact_has_actionable_error(tmp_path) -> None:
    with pytest.raises(FileNotFoundError, match="Run the training command"):
        load_model(tmp_path / "missing.joblib")
