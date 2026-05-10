# Open-Model Financial Statement Fraud Detection

This project is a modular, open-model implementation inspired by **Improving Financial Statement Fraud Detection: A Large Language Model Processing Approach**.

It keeps the working Kaggle code logic you tested, but separates it into reusable modules and adds test cases to check whether the implementation follows the paper-style workflow.

## What the project implements

The paper has three main stages:

1. Paragraph-level processing and paragraph embeddings.
2. Fraud-relevant word/change representation.
3. Fraud detection with machine-learning models.

This project follows the same structure for the Amit Kedia Kaggle dataset:

```text
Raw Fillings text
  -> clean labels/text
  -> word-based paragraph-like chunks
  -> open Hugging Face embeddings
  -> document embedding + category embedding + fraud-word features
  -> flattened vector
  -> Logistic Regression / SVM / Random Forest / XGBoost
  -> accuracy, precision, recall, F1, ROC-AUC, PR-AUC
```

## Important limitation

The original paper uses consecutive-year MD&A pairs and builds ADD/DEL/UP/DOWN change trajectories. The Amit Kedia Kaggle dataset is a single-filing classification dataset and does not provide company-year sequences. Therefore, the main pipeline is a **single-filing adaptation**.

To support paper-compliance checking, the package still includes `trajectory.py`, which implements synthetic/future-data ADD/DEL/UP/DOWN logic.

## Project structure

```text
open_fraud_detection_paper_style/
├── run_kaggle.py
├── requirements.txt
├── pyproject.toml
├── README.md
├── src/
│   └── fraud_detection/
│       ├── config.py
│       ├── data.py
│       ├── preprocessing.py
│       ├── lexicons.py
│       ├── embeddings.py
│       ├── features.py
│       ├── trajectory.py
│       ├── modeling.py
│       ├── paper_checks.py
│       └── main.py
└── tests/
    ├── test_data.py
    ├── test_preprocessing.py
    ├── test_lexicons.py
    ├── test_features.py
    ├── test_trajectory.py
    └── test_modeling_and_report.py
```

## Run on Kaggle

Install packages:

```bash
pip install -r requirements.txt
```

Run the full pipeline:

```bash
python run_kaggle.py \
  --csv_path /kaggle/input/datasets/amitkedia/financial-statement-fraud-data/Final_Dataset.csv
```

Or run it as a package:

```bash
python -m fraud_detection.main \
  --csv_path /kaggle/input/datasets/amitkedia/financial-statement-fraud-data/Final_Dataset.csv
```

## Run tests

```bash
pytest -q
```

The tests check:

- yes/no label mapping keeps both classes;
- long filing text is split into paragraph-like chunks;
- the implementation has the nine fraud-related categories used in the paper-style design;
- flattened feature dimensions are correct;
- ADD/DEL/UP/DOWN trajectory logic works on synthetic adjacent-year examples;
- evaluation metrics include precision, recall, F1, ROC-AUC and PR-AUC;
- a paper-compliance report is generated.

## Expected outputs

After running the pipeline, outputs are written to:

```text
./outputs_open_fraud_model/
```

Main files:

```text
X_open_model_features.npy
 y_labels.npy
cleaned_dataset.csv
fraud_word_features.csv
cross_validation_results.csv
holdout_test_results.csv
paper_compliance_report.json
best_model_<MODEL>.pkl
```

## Notes

- No OpenAI API key is required.
- The default model is `sentence-transformers/all-MiniLM-L6-v2`.
- The model download warning about unauthenticated Hugging Face requests is normal. You can optionally set a HF token for faster downloads, but it is not required.
