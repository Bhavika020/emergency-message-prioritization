# Dataset Setup

The project defaults to the Hugging Face dataset `AijazAli7/humaid-ner`. Its published train, validation, and test splits are loaded on demand by the training and evaluation commands; the dataset is not downloaded during installation. The dataset card reports 53,531 training, 7,788 validation, and 15,159 test records, and lists the `text` and `humanitarian_category` columns used here.

The dataset is an adaptation of HumAID and is distributed under CC BY-NC-SA 4.0. Review the [dataset card](https://huggingface.co/datasets/AijazAli7/humaid-ner), the license, and platform terms before use or redistribution. Dataset terms are separate from this repository's code license. The adapted release notes that the original authors do not necessarily endorse it.

For an offline/local copy, place CSV files at `data/raw/train.csv`, `data/raw/validation.csv`, and `data/raw/test.csv`. Each must include the configured text and label columns (`text` and `humanitarian_category` by default). In `configs/config.yaml`, set `dataset.source` to `local`. Do not commit the files; local data paths are ignored by Git.
