"""Week 03: regression model comparison on a small synthetic numeric dataset."""
from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "regression_results.txt"


def metrics(y_true, y_pred):
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": mean_squared_error(y_true, y_pred) ** 0.5,
        "R2": r2_score(y_true, y_pred),
    }


def main():
    # Self-created fictional teaching data: one numeric input and one numeric target.
    # A mild curved relationship makes a polynomial model worth comparing.
    X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15], dtype=float).reshape(-1, 1)
    y = np.array([4.2, 6.1, 8.4, 10.8, 13.9, 17.1, 20.8, 24.9, 29.5, 34.2, 39.7, 45.1, 51.2, 57.4, 64.1])

    # Same development split is used to compare all three models.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_dev, y_dev, test_size=0.25, random_state=42
    )

    models = {
        "Dummy Regressor (mean)": DummyRegressor(strategy="mean"),
        "Linear Regression": LinearRegression(),
        "Polynomial Regression (degree=2)": make_pipeline(
            PolynomialFeatures(degree=2, include_bias=False),
            StandardScaler(),
            LinearRegression()
        ),
    }

    lines = [
        "WEEK 03 - REGRESSION RESULTS",
        "=" * 34,
        "Dataset: self-created synthetic teaching data (15 rows)",
        "Feature: x = fictional input measurement (numeric)",
        "Target: y = fictional response value (numeric)",
        "Split: 60% train / 20% validation / 20% held-out test",
        "",
        "Validation metrics (lower MAE/RMSE is better; higher R2 is better):",
    ]
    validation = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_val)
        validation[name] = metrics(y_val, pred)
        m = validation[name]
        lines.append(f"  {name}: MAE={m['MAE']:.4f}, RMSE={m['RMSE']:.4f}, R2={m['R2']:.4f}")

    # Select using validation RMSE, then refit on all development data.
    selected_name = min(validation, key=lambda name: validation[name]["RMSE"])
    selected_model = models[selected_name]
    selected_model.fit(X_dev, y_dev)
    test_pred = selected_model.predict(X_test)
    test_metrics = metrics(y_test, test_pred)

    lines += [
        "",
        f"Selected model by validation RMSE: {selected_name}",
        "Held-out test metrics:",
        f"  MAE={test_metrics['MAE']:.4f}",
        f"  RMSE={test_metrics['RMSE']:.4f}",
        f"  R2={test_metrics['R2']:.4f}",
        "Held-out predictions:",
    ]
    for x_value, actual, predicted in zip(X_test.ravel(), y_test, test_pred):
        lines.append(f"  x={x_value:.1f}: actual={actual:.2f}, predicted={predicted:.2f}")
    lines += [
        "",
        "Observation: the polynomial model can represent curvature that a straight",
        "line cannot; the dummy model is a baseline that predicts the training mean.",
        "Regression produces a numeric value because its target is continuous.",
        "Limit: this tiny synthetic dataset is fictional and is only for learning;",
        "it does not represent a real deployment or establish external accuracy."
    ]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
