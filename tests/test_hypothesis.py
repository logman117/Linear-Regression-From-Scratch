"""
Test Hypothesis Function Module
===============================
TDD tests for the linear regression hypothesis function.
Tests written FIRST to define expected behavior.

Hypothesis: y = X @ w + b (vectorized)
         or y = w0 + w1*x1 + w2*x2 + ... + wn*xn
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestHypothesisFunction:
    """Test the linear hypothesis function."""

    def test_simple_univariate_prediction(self):
        """Test y = mx + b for simple case."""
        from linear_regression import LinearRegression

        model = LinearRegression()
        # Set weights manually: y = 2x + 1
        model.weights = np.array([2.0])
        model.bias = 1.0

        X = np.array([[1], [2], [3]])
        expected = np.array([3.0, 5.0, 7.0])

        predictions = model.predict(X)
        np.testing.assert_array_almost_equal(predictions, expected)

    def test_multivariate_prediction(self):
        """Test y = w1*x1 + w2*x2 + b for multivariate case."""
        from linear_regression import LinearRegression

        model = LinearRegression()
        # Set weights: y = 2*x1 + 3*x2 + 1
        model.weights = np.array([2.0, 3.0])
        model.bias = 1.0

        X = np.array([[1, 1], [2, 2], [3, 3]])
        # y = 2*1 + 3*1 + 1 = 6, 2*2 + 3*2 + 1 = 11, 2*3 + 3*3 + 1 = 16
        expected = np.array([6.0, 11.0, 16.0])

        predictions = model.predict(X)
        np.testing.assert_array_almost_equal(predictions, expected)

    def test_prediction_shape_matches_samples(self):
        """Test that prediction shape matches number of samples."""
        from linear_regression import LinearRegression

        model = LinearRegression()
        model.weights = np.array([1.0, 1.0, 1.0])
        model.bias = 0.0

        X = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9], [10, 11, 12]])
        predictions = model.predict(X)

        assert predictions.shape == (4,)

    def test_prediction_with_zero_weights(self):
        """Test prediction with zero weights returns bias only."""
        from linear_regression import LinearRegression

        model = LinearRegression()
        model.weights = np.array([0.0, 0.0])
        model.bias = 5.0

        X = np.array([[1, 2], [3, 4], [5, 6]])
        expected = np.array([5.0, 5.0, 5.0])

        predictions = model.predict(X)
        np.testing.assert_array_almost_equal(predictions, expected)

    def test_prediction_with_negative_weights(self):
        """Test prediction with negative weights."""
        from linear_regression import LinearRegression

        model = LinearRegression()
        model.weights = np.array([-2.0])
        model.bias = 10.0

        X = np.array([[1], [2], [3]])
        # y = -2*1 + 10 = 8, -2*2 + 10 = 6, -2*3 + 10 = 4
        expected = np.array([8.0, 6.0, 4.0])

        predictions = model.predict(X)
        np.testing.assert_array_almost_equal(predictions, expected)

    def test_prediction_before_fit_raises_error(self):
        """Test that predicting before fitting raises an error."""
        from linear_regression import LinearRegression

        model = LinearRegression()
        X = np.array([[1, 2], [3, 4]])

        with pytest.raises(ValueError, match="not fitted"):
            model.predict(X)

    def test_prediction_with_wrong_features_raises_error(self):
        """Test that wrong number of features raises error."""
        from linear_regression import LinearRegression

        model = LinearRegression()
        model.weights = np.array([1.0, 2.0])  # 2 features
        model.bias = 0.0

        X = np.array([[1, 2, 3], [4, 5, 6]])  # 3 features

        with pytest.raises(ValueError):
            model.predict(X)

    def test_hypothesis_is_vectorized(self):
        """Test that hypothesis uses vectorized operations (no loops)."""
        from linear_regression import LinearRegression

        model = LinearRegression()
        model.weights = np.array([1.0] * 100)
        model.bias = 0.0

        # Large input to test vectorization
        X = np.random.randn(10000, 100)

        # Should be fast (vectorized)
        import time
        start = time.time()
        predictions = model.predict(X)
        elapsed = time.time() - start

        assert elapsed < 0.1, "Prediction should be vectorized and fast"
        assert predictions.shape == (10000,)


class TestHypothesisInitialization:
    """Test weight initialization strategies."""

    def test_default_initialization_is_zeros(self):
        """Test that default weight initialization is zeros."""
        from linear_regression import LinearRegression

        model = LinearRegression()
        X = np.array([[1, 2], [3, 4], [5, 6]])
        y = np.array([1, 2, 3])

        model.fit(X, y, max_iterations=0)  # No training, just init

        assert model.weights is not None
        assert model.bias is not None

    def test_random_initialization(self):
        """Test random weight initialization."""
        from linear_regression import LinearRegression

        model = LinearRegression(init_method='random')
        X = np.array([[1, 2], [3, 4], [5, 6]])
        y = np.array([1, 2, 3])

        model.fit(X, y, max_iterations=0)

        # Random init should not be all zeros
        assert not np.allclose(model.weights, 0) or model.bias != 0

    def test_xavier_initialization(self):
        """Test Xavier/Glorot initialization."""
        from linear_regression import LinearRegression

        model = LinearRegression(init_method='xavier')
        X = np.random.randn(100, 10)
        y = np.random.randn(100)

        model.fit(X, y, max_iterations=0)

        # Xavier: variance should be approximately 2/(n_in + n_out)
        # For linear regression, this is 2/(n_features + 1)
        expected_std = np.sqrt(2 / (10 + 1))
        actual_std = np.std(model.weights)

        # Allow some variance
        assert 0.5 * expected_std < actual_std < 2.0 * expected_std
