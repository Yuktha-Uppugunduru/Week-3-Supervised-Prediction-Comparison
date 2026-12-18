"""Week 03: supervised classification model comparison.

Dataset: built-in scikit-learn Wine dataset.
Models: Logistic Regression, K-Nearest Neighbours, and Support Vector Machine.
Scaling is performed inside each Pipeline to avoid preprocessing leakage.
"""
from pathlib import Path
import json
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "classification_results.txt"


def main():
    data = load_wine()
    X, y = data.data, data.target
    feature_names = data.feature_names
    target_names = data.target_names

    # First split: development data for training/validation; final test set stays untouched.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=42, stratify=y_dev
    )

    models = {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(max_iter=5000, random_state=42))
        ]),
        "KNN (k=5)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", KNeighborsClassifier(n_neighbors=5))
        ]),
        "SVM (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("model", SVC(kernel="rbf", C=1.0, gamma="scale"))
        ]),
    }

    validation_scores = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        validation_scores[name] = accuracy_score(y_val, model.predict(X_val))

    selected_name = max(validation_scores, key=validation_scores.get)
    selected_model = models[selected_name]

    # Refit the selected configuration on all development data, then evaluate once on held-out data.
    selected_model.fit(X_dev, y_dev)
    test_predictions = selected_model.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_predictions)

    lines = [
        "WEEK 03 - CLASSIFICATION RESULTS",
        "=" * 38,
        "Dataset: scikit-learn built-in Wine dataset",
        f"Rows: {len(X)} | Features: {X.shape[1]} | Classes: {len(target_names)}",
        f"Features: {', '.join(feature_names)}",
        "Target: wine cultivar category (0, 1, or 2)",
        "Split: 60% train / 20% validation / 20% held-out test (stratified)",
        "",
        "Validation accuracy:",
    ]
    lines += [f"  {name}: {score:.4f}" for name, score in validation_scores.items()]
    lines += [
        "",
        f"Selected model: {selected_name}",
        f"Held-out test accuracy: {test_accuracy:.4f}",
        "",
        "Held-out confusion matrix (rows=true, columns=predicted):",
        str(confusion_matrix(y_test, test_predictions)),
        "",
        "Held-out classification report:",
        classification_report(y_test, test_predictions, target_names=target_names, zero_division=0),
        "Example held-out predictions (first 5):",
    ]
    for i, (actual, predicted) in enumerate(zip(y_test[:5], test_predictions[:5]), start=1):
        lines.append(f"  Example {i}: actual={target_names[actual]}, predicted={target_names[predicted]}")
    lines += [
        "",
        "Observation: validation scores can differ because each algorithm separates",
        "the classes differently. Scaling is important for distance/margin-based",
        "models such as KNN and SVM because feature units and magnitudes vary.",
        "Limit: this is a teaching dataset; results do not establish performance",
        "on unrelated real-world wine or production data."
    ]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
