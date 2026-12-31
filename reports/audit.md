# Original Notebook Audit

Reviewed source: `emergency_message_prioritization.ipynb` (34 cells). The notebook contains 24 executed code cells and 59 saved outputs across 23 cells. The scores below are historical notebook-reported results and have not necessarily been independently reproduced by the refactored implementation.

## Correct and Preserved

- Loads `AijazAli7/humaid-ner` with official train, validation, and test splits.
- Maps the ten source humanitarian categories to four project categories.
- Compares TF-IDF with Logistic Regression and LinearSVC; the vectorizer is inside each scikit-learn pipeline, so fitting occurs on training messages only.
- Selects the classical baseline by validation macro F1, then reports held-out test metrics.
- Uses class-balanced classifiers, per-class classification reports, and confusion matrices.
- Includes an optional `roberta-base` fine-tuning experiment using the same official splits.

## Issues Addressed or Documented

- The transformer section is titled DistilBERT but sets `MODEL_NAME = "roberta-base"`; the refactor calls it RoBERTa consistently.
- The transformer `LabelEncoder` is fit using train, validation, and test labels. The refactor uses the fixed, documented four-label mapping instead.
- Original cleaning removed hashtags and all punctuation. The shared cleaner removes URLs and handles but retains hashtag words, punctuation, negation, urgency terms, and Unicode text.
- Comparison charts duplicate rounded metrics as hard-coded arrays. The refactor does not ship that chart; evaluation reports are computed from model predictions.
- Notebook EDA repeats transformations and relies on notebook state. Reusable loading, cleaning, training, evaluation, and prediction now live in modules.
- The original uses notebook-oriented installation and writes artifacts to the current directory. The refactor uses project-relative configurable paths.

## Results Present in Saved Output

- TF-IDF Logistic Regression test report: accuracy `0.85`, macro F1 `0.85`, weighted F1 `0.85` (rounded in the saved output).
- RoBERTa test report: accuracy `0.87`, macro F1 `0.87`, weighted F1 `0.88` (rounded in the saved output).

These values are retained as historical notebook output only. They are not claims that the refactored modules reproduce the results.

The preserved notebook contains saved outputs from three cells that print sample dataset messages. A simple scan found no email-like strings or obvious credential patterns, but it is not a complete privacy review. These cells were left unchanged to preserve the original notebook; review the outputs against dataset terms and privacy expectations before a public release.

## Intentionally Unchanged

- The original notebook is copied byte-for-byte into `notebooks/` as a recoverable demonstration.
- The four-category task and the original mapping from HumAID's ten categories are preserved.
- Both original model families remain available: a CPU-friendly TF-IDF baseline and optional RoBERTa fine-tuning.
