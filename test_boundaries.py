"""Boundary tests for the assignment's small numeric walkthrough input."""
import unittest
import numpy as np
from sklearn.linear_model import LinearRegression


def fit_and_predict(rows, query):
    """Validate numeric input and return a fitted model's prediction."""
    if rows is None or len(rows) == 0:
        raise ValueError("Training rows must not be empty.")
    arr = np.asarray(rows, dtype=float)
    if arr.ndim != 2 or arr.shape[1] != 2:
        raise ValueError("Rows must contain (x, y) pairs.")
    if not np.isfinite(arr).all():
        raise ValueError("Training rows must contain finite numeric values.")
    if query is None or not np.isfinite(float(query)):
        raise ValueError("Query must be a finite number.")
    model = LinearRegression().fit(arr[:, :1], arr[:, 1])
    return float(model.predict(np.array([[float(query)]]))[0])


class BoundaryTests(unittest.TestCase):
    def setUp(self):
        self.rows = [(1, 2), (2, 4), (3, 6)]

    def test_empty_training_data_rejected(self):
        with self.assertRaises(ValueError):
            fit_and_predict([], 4)

    def test_single_training_row_supported(self):
        result = fit_and_predict([(2, 5)], 2)
        self.assertAlmostEqual(result, 5.0)

    def test_zero_query_supported(self):
        result = fit_and_predict(self.rows, 0)
        self.assertTrue(np.isfinite(result))

    def test_negative_query_supported(self):
        result = fit_and_predict(self.rows, -2)
        self.assertTrue(np.isfinite(result))

    def test_duplicate_rows_supported(self):
        result = fit_and_predict([(1, 2), (1, 2), (2, 4)], 3)
        self.assertTrue(np.isfinite(result))

    def test_non_numeric_or_infinite_query_rejected(self):
        with self.assertRaises((ValueError, TypeError)):
            fit_and_predict(self.rows, float("inf"))


if __name__ == "__main__":
    unittest.main()
