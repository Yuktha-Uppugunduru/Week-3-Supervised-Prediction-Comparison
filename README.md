# Week 03 – Supervised Prediction Comparison

## Overview
This practical compares supervised classification and regression algorithms using Python and scikit-learn.

### Included work
- **Classification:** built-in scikit-learn Wine dataset; Logistic Regression, KNN (k=5), and RBF SVM.
- **Preprocessing:** `StandardScaler` is placed inside each classification pipeline to prevent data leakage.
- **Validation:** training/validation comparison; the selected classifier is refit on the development data and evaluated on untouched held-out examples.
- **Regression:** 15-row synthetic numeric dataset; Dummy Regressor, Linear Regression, and a degree-2 Polynomial Regression pipeline are compared on the same development split.
- **Walkthrough:** a separate, self-contained walkthrough script with sample inputs.
- **Testing:** basic boundary/error checks are included in `tests/test_boundaries.py`.

## Folder structure
```text
week-03-supervised-prediction/
├── classification/classification.py
├── regression/regression.py
├── walkthrough/walkthrough.py
├── tests/test_boundaries.py
├── outputs/
├── screenshots/
├── requirements.txt
└── README.md
```

## Requirements
- Python 3.9 or newer
- numpy
- scikit-learn

Install dependencies:
```bash
python -m pip install -r requirements.txt
```

## Run the project
Run these commands from the project root:
```bash
python classification/classification.py
python regression/regression.py
python walkthrough/walkthrough.py
```
The scripts print their results and save text outputs under `outputs/`.

Run boundary tests:
```bash
python -m unittest discover -s tests -v
```

## Data provenance
- Classification data: built-in `load_wine()` dataset distributed with scikit-learn; no external download or manually collected records.
- Regression data: 15 fictional rows created directly in `regression/regression.py` for this assignment.
- Walkthrough data: five fictional sample rows embedded in `walkthrough/walkthrough.py`. The assignment clarification says to reuse the Sheet 3 sample inputs. The actual Sheet 3 content was not attached in this chat, so replace `INPUT_ROWS` with the exact Sheet 3 values if your course sheet uses different values.

## Feature and target definitions
- **Classification:** 13 chemical measurement features from the Wine dataset; target is the wine cultivar class (three categories).
- **Regression:** one numeric input feature `x`; target `y` is a numeric response value.
- **Walkthrough:** one numeric input `x`; target `y` is a numeric response value.

## Validation and evaluation
- Classification: stratified 60% training, 20% validation, and 20% held-out test split (random state 42). Validation accuracy selects among the three classifiers. The chosen model is refit on the full development set before the held-out test evaluation.
- Regression: 60% training, 20% validation, and 20% held-out test split (random state 42). The three regressors use the same split; validation RMSE selects the model. It is refit on the development set before held-out evaluation.
- Metrics and actual outputs are recorded in `outputs/`.

## Key observations
1. Feature scaling is especially important for KNN because it relies on distances, and for SVM because feature magnitudes affect its optimization and kernel distances.
2. A dummy regressor provides a baseline. Linear regression fits a straight-line relationship, while polynomial features allow a curved relationship.
3. Classification predicts a **category** (wine class); regression predicts a **numeric quantity**.

## Boundary and regression tests
The tests check empty input handling, a single valid input, zero and negative values, and duplicate values. They also verify that invalid/empty prediction input is rejected by the walkthrough helper logic. Re-run the tests after making changes.

## Limits
These are educational examples and small datasets. Validation/test scores describe only these particular splits and datasets. They must not be presented as expected performance on unrelated real-world or production data.
