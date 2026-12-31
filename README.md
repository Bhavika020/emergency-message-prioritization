# Emergency Message Prioritization

A reproducible text-classification project that groups disaster-related messages into four broad operational categories. The project preserves the original notebook's task and model families while moving repeatable training, evaluation, and prediction into Python modules.

## Problem and Intended Use

During a disaster, short social-media messages can contain requests for help, reports of damage, or casualty information. This project explores how NLP can help triage those messages for human review. It is a research and educational prototype, not a dispatch system, verified emergency service, or replacement for official response procedures.

## Features

- HumAID's published train, validation, and test splits, with a documented ten-to-four label mapping.
- TF-IDF + Logistic Regression and LinearSVC baselines; validation macro F1 selects the artifact.
- Optional `roberta-base` fine-tuning with class-weighted loss and validation-based early stopping.
- Shared, conservative text normalization for training and inference.
- Held-out test metrics, per-class reports, confusion-matrix CSV/PNG, and a small offline pytest suite.
- Local CSV or Hugging Face dataset loading; no dataset or model weights are downloaded at install time.

## Architecture

```mermaid
flowchart LR
    A[HumAID source or local CSV] --> B[Validate official splits and map labels]
    B --> C[Normalize text]
    C --> D[TF-IDF fitted on training split]
    D --> E[Logistic Regression / LinearSVC]
    E --> F[Validation macro-F1 selection]
    F --> G[Saved pipeline artifact]
    G --> H[Held-out test report]
    G --> I[Message prediction]
    C --> J[Optional RoBERTa tokenizer and fine-tuning]
    J --> K[Saved transformer and tokenizer]
    K --> H
    K --> I
```

## Repository Layout

```text
.
├── .github/
│   ├── copilot-instructions.md
│   └── workflows/tests.yml
├── configs/config.yaml
├── data/
│   ├── .gitkeep
│   └── README.md
├── models/.gitkeep
├── notebooks/emergency_message_prioritization.ipynb
├── reports/
│   ├── audit.md
│   └── figures/.gitkeep
├── src/emergency_prioritizer/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── features.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── transformer.py
│   └── utils.py
├── tests/
│   ├── test_data_loader.py
│   ├── test_prediction.py
│   ├── test_preprocessing.py
│   └── test_training_pipeline.py
├── .gitignore
├── LICENSE
├── pyproject.toml
├── README.md
└── requirements.txt
```

Generated models, downloaded datasets, and evaluation outputs are ignored by Git.

## Dataset and Labels

The source in the original notebook is [`AijazAli7/humaid-ner`](https://huggingface.co/datasets/AijazAli7/humaid-ner). Its card lists `text`, `humanitarian_category`, entity annotations and record IDs, and the official splits: 53,531 train, 7,788 validation, and 15,159 test rows. Those figures are dataset-card metadata, not counts computed by this project.

The notebook maps ten source labels into four broader targets:

| Project category | Source labels |
| --- | --- |
| Rescue Request | `requests_or_urgent_needs`, `missing_or_found_people`, `rescue_volunteering_or_donation_effort` |
| Infrastructure Damage | `infrastructure_and_utility_damage` |
| Casualties | `injured_or_dead_people` |
| Not Relevant | `caution_and_advice`, `displaced_people_and_evacuations`, `not_humanitarian`, `other_relevant_information`, `sympathy_and_support` |

This mapping intentionally collapses distinct types of information. In particular, volunteering and donations are not necessarily immediate rescue requests. Inspect errors and consider whether this taxonomy fits your use case.

The dataset adaptation is distributed under CC BY-NC-SA 4.0 and is intended for non-commercial research. It is not included in this repository. See [data/README.md](data/README.md) and the dataset card for attribution, usage restrictions, and the original HumAID source. The repository's MIT license applies to project code only, not to the dataset.

## Models and Method

The default path uses a scikit-learn `Pipeline` containing a word-level TF-IDF vectorizer (unigrams and bigrams) and either balanced Logistic Regression or balanced LinearSVC. Each candidate is fit only on train, compared on validation using macro F1, then the selected model is evaluated once on the test split. Logistic Regression can return model probability estimates; these are not guaranteed to be calibrated. LinearSVC does not expose probabilities, so prediction returns `null` for that field.

The optional transformer follows the notebook's actual implementation: `roberta-base`, not DistilBERT. It uses fixed project label IDs, class-weighted cross entropy computed from the training split, dynamic padding, and validation macro-F1 early stopping. Hugging Face downloads model weights only when this option is run. The model can run on CPU, but training is substantially slower and resource-intensive.

Text normalization HTML-unescapes content, removes URLs and account handles, removes the `#` marker but keeps hashtag words, and normalizes whitespace. It preserves punctuation, negation, urgency wording, and Unicode characters.

## Notebook-Reported Results

The original notebook contains saved output showing rounded test metrics:

| Model | Accuracy | Macro F1 | Weighted F1 |
| --- | ---: | ---: | ---: |
| TF-IDF Logistic Regression | 0.85 | 0.85 | 0.85 |
| RoBERTa | 0.87 | 0.87 | 0.88 |

These are historical notebook outputs, not results generated by this repository. The original notebook contains 34 cells, including 24 executed code cells, with 59 saved outputs across 23 cells. These historical results have not necessarily been independently reproduced by the refactored implementation. Run training and evaluation to produce fresh reports under `reports/`.

The original notebook is preserved unchanged, including saved outputs from cells that display sample dataset messages. Those outputs were not cleared because the notebook was required to remain intact. Before making a public GitHub release, review whether redistributing these examples complies with the dataset license and privacy expectations; a simple scan found no email-like strings or obvious credential patterns, but it is not a complete privacy audit.

## Installation

Python 3.10 or newer is required. From the repository root:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

On macOS/Linux, activate with `source .venv/bin/activate` instead. Installation adds the Hugging Face `datasets` package but does not fetch the dataset or model weights.

## Dataset Setup

The default config loads `AijazAli7/humaid-ner` on the first training/evaluation run. This requires internet access and accepts the dataset's license. No dataset download happens at package installation.

For local CSV input, create `data/raw/train.csv`, `data/raw/validation.csv`, and `data/raw/test.csv`, each containing `text` and `humanitarian_category`, then set `dataset.source: local` in `configs/config.yaml`. Keep dataset files out of Git.

## Train, Evaluate, and Predict

```powershell
emergency-train
emergency-evaluate
emergency-predict --message "Need rescue help, people trapped near the flooded bridge"
```

Equivalent module commands are `python -m emergency_prioritizer.train`, `python -m emergency_prioritizer.evaluate`, and `python -m emergency_prioritizer.predict`. Training compares both baselines on validation and writes the selected artifact to `models/best_emergency_baseline.joblib`. Evaluation uses only the test split and writes JSON/CSV reports plus a confusion-matrix image under `reports/` and `reports/figures/`.

Prediction prints a category and, for Logistic Regression only, per-class `predict_proba` estimates. These are scores, not calibrated confidence. Use `--model-path` to select a different saved model directory.

## Optional RoBERTa

Install transformer dependencies separately, then fine-tune:

```powershell
python -m pip install -e ".[transformer]"
emergency-train-transformer
emergency-evaluate --model-path models/roberta_emergency
emergency-predict --model-path models/roberta_emergency --message "Need rescue help, people trapped near the flooded bridge"
```

This run downloads `roberta-base` weights from Hugging Face and writes a separate model directory. CPU execution is supported but may be slow; CUDA is used automatically when available. For a GPU runtime, Google Colab is one option. No model weights are downloaded automatically by the standard installation.

## Google Colab

Place or clone this repository into a Colab session, change to the repository root, and install it with `!pip install -e ".[dev]"`. Then run the same `!emergency-train`, `!emergency-evaluate`, and `!emergency-predict --message "..."` commands. Open `notebooks/emergency_message_prioritization.ipynb` to view the original end-to-end notebook. Its original cells and saved outputs are preserved; use the modular commands for the audited, repeatable workflow. Transformer training is optional and can consume significant time, memory, network, and storage.

## Configuration and Testing

Edit `configs/config.yaml` to change the data source/columns, TF-IDF settings, candidate models, transformer settings, seed, or artifact locations. Run tests without downloading HumAID or model weights:

```powershell
python -m pytest -q
```

The GitHub Actions workflow runs Ruff and the same offline tests on pushes and pull requests. Run the source/test lint check locally with `ruff check src tests`.

Last verified in the active workspace with Python 3.13.5: `ruff check src tests` passed and `python -m pytest -q` reported 14 passed. The end-to-end test uses synthetic local CSV data. Full training/evaluation on HumAID and RoBERTa fine-tuning were not run in that validation.

## Limitations and Ethics

- Category predictions can be wrong, especially on ambiguous, multilingual, new, or out-of-distribution messages.
- The four-class mapping merges semantically different source categories, and the data is imbalanced.
- Social-media data may be stale, noisy, location-sensitive, or personally identifying. Do not use model output to identify, profile, or contact people.
- False negatives and false positives can both cause harm. A human responder must review any output; the model must never be the sole basis for emergency decisions.
- Dataset adaptation and annotation limitations, platform terms, local law, and non-commercial license restrictions remain applicable.
- No production suitability, reliability, calibration, or performance guarantee is claimed.

## Future Work

Possible next steps include a careful error analysis by disaster type, calibrating or thresholding outputs with a separate validation protocol, evaluating the label mapping with domain experts, monitoring distribution shift, and publishing reproducible environment details for independently rerun experiments.

## Contributing

Use an isolated environment, run `python -m pytest -q`, and keep tests independent of network access and large model weights. Document any changes to labels, data provenance, preprocessing, or evaluation splits. Do not add datasets, model weights, secrets, or personal paths to commits.

## License and Acknowledgments

Project code is licensed under the MIT License in [LICENSE](LICENSE). The dataset has separate CC BY-NC-SA 4.0 terms; see [data/README.md](data/README.md).

Dataset citation: Aijaz Ali et al., HUMAID-NER, 2026, [doi:10.62019/zabvxd97](https://doi.org/10.62019/zabvxd97). Original HumAID citation: Firoj Alam, Umair Qazi, Muhammad Imran, and Ferda Ofli, “HumAID: Human-Annotated Disaster Incidents Data from Twitter with Deep Learning Benchmarks,” ICWSM 15(1), 2021, [doi:10.1609/icwsm.v15i1.18116](https://doi.org/10.1609/icwsm.v15i1.18116). The dataset card notes that the original authors do not necessarily endorse the adaptation.

The optional pretrained weights come from [`FacebookAI/roberta-base`](https://huggingface.co/FacebookAI/roberta-base), whose model card lists an MIT license. That license applies to those weights, not to the dataset or this project's own code license. Cite Yinhan Liu et al., “RoBERTa: A Robustly Optimized BERT Pretraining Approach,” 2019, [arXiv:1907.11692](https://arxiv.org/abs/1907.11692).

## Testing
The project includes an automated test suite implemented using pytest

# Test Results
Total tests : 14
Passed : 14
Failed : 0
Execution time : 5.39 seconds

Run the test suite using
python -m pytest -v

All tests passes during local verification on python 3.13.5 with pytest 8.3.4
