"""Week 03: separate reproducible hands-on walkthrough.

The assignment clarification says to reuse the sample-style inputs/code from Sheet 3
and that there is no hidden download. Since the actual Sheet 3 page was not attached
to this chat, this folder includes a small self-contained walkthrough input so the
project runs end-to-end. Replace INPUT_ROWS with the exact Sheet 3 rows if they differ.
"""
from pathlib import Path
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "outputs" / "walkthrough_results.txt"

# Small supplied-in-code sample input (fictional teaching values).
INPUT_ROWS = [
    (1, 2.1), (2, 4.0), (3, 6.2), (4, 8.1), (5, 10.2),
]


def main():
    rows = np.asarray(INPUT_ROWS, dtype=float)
    X = rows[:, 0].reshape(-1, 1)
    y = rows[:, 1]

    model = LinearRegression()
    model.fit(X, y)
    predictions = model.predict(X)
    mae = mean_absolute_error(y, predictions)

    lines = [
        "WEEK 03 - WALKTHROUGH OUTPUT",
        "=" * 34,
        f"Input rows: {len(rows)}",
        f"Input feature x: {X.ravel().tolist()}",
        f"Numeric target y: {y.tolist()}",
        f"Learned slope: {model.coef_[0]:.4f}",
        f"Learned intercept: {model.intercept_:.4f}",
        f"Predictions: {[round(v, 3) for v in predictions]}",
        f"Training MAE: {mae:.4f}",
        f"Prediction for x=6: {model.predict(np.array([[6.0]]))[0]:.3f}",
        "",
        "Observation: the fitted line captures the near-linear pattern in this",
        "small example. Training error is not an unbiased estimate of future",
        "performance because these same rows were used to fit the model.",
    ]
    OUTPUT.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
