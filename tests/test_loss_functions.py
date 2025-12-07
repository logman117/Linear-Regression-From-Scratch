"""
Test Loss Functions Module
==========================
TDD tests for loss function implementations.
Tests written FIRST to define expected behavior.

Loss Functions:
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (coefficient of determination)
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestMeanSquaredError:
    """Test Mean Squared Error loss function."""

    def test_mse_perfect_prediction(self):
        """Test MSE is 0 for perfect predictions."""
        from loss_functions import mean_squared_error

        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 3.0])

        mse = mean_squared_error(y_true, y_pred)
        assert mse == 0.0

    def test_mse_simple_case(self):
        """Test MSE for a simple case."""
        from loss_functions import mean_squared_error

        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 2.0, 2.0])

        # Errors: [1, 0, -1], Squared: [1, 0, 1], Mean: 2/3
        mse = mean_squared_error(y_true, y_pred)
        assert np.isclose(mse, 2/3)

    def test_mse_is_always_positive(self):
        """Test MSE is always non-negative."""
        from loss_functions import mean_squared_error

        for _ in range(10):
            y_true = np.random.randn(100)
            y_pred = np.random.randn(100)
            mse = mean_squared_error(y_true, y_pred)
            assert mse >= 0

    def test_mse_symmetric(self):
        """Test that MSE is symmetric (order doesn't matter for error sign)."""
        from loss_functions import mean_squared_error

        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([3.0, 2.0, 1.0])

        # Swapping should give same result
        mse1 = mean_squared_error(y_true, y_pred)
        mse2 = mean_squared_error(y_pred, y_true)

        assert np.isclose(mse1, mse2)

    def test_mse_single_sample(self):
        """Test MSE with single sample."""
        from loss_functions import mean_squared_error

        y_true = np.array([5.0])
        y_pred = np.array([3.0])

        mse = mean_squared_error(y_true, y_pred)
        assert mse == 4.0  # (5-3)^2 = 4

    def test_mse_large_errors(self):
        """Test MSE with large errors."""
        from loss_functions import mean_squared_error

        y_true = np.array([0.0, 0.0])
        y_pred = np.array([100.0, 100.0])

        mse = mean_squared_error(y_true, y_pred)
        assert mse == 10000.0


class TestMeanAbsoluteError:
    """Test Mean Absolute Error loss function."""

    def test_mae_perfect_prediction(self):
        """Test MAE is 0 for perfect predictions."""
        from loss_functions import mean_absolute_error

        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([1.0, 2.0, 3.0])

        mae = mean_absolute_error(y_true, y_pred)
        assert mae == 0.0

    def test_mae_simple_case(self):
        """Test MAE for a simple case."""
        from loss_functions import mean_absolute_error

        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([2.0, 2.0, 2.0])

        # Errors: [1, 0, -1], Absolute: [1, 0, 1], Mean: 2/3
        mae = mean_absolute_error(y_true, y_pred)
        assert np.isclose(mae, 2/3)

    def test_mae_less_sensitive_to_outliers_than_mse(self):
        """Test that MAE is less sensitive to outliers than MSE."""
        from loss_functions import mean_squared_error, mean_absolute_error

        # Normal case
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        mse_normal = mean_squared_error(y_true, y_pred)
        mae_normal = mean_absolute_error(y_true, y_pred)

        # With outlier
        y_pred_outlier = np.array([1.0, 2.0, 3.0, 4.0, 105.0])  # One huge error

        mse_outlier = mean_squared_error(y_true, y_pred_outlier)
        mae_outlier = mean_absolute_error(y_true, y_pred_outlier)

        # MSE increase should be proportionally larger than MAE increase
        mse_increase = mse_outlier - mse_normal
        mae_increase = mae_outlier - mae_normal

        assert mse_increase > mae_increase


class TestRootMeanSquaredError:
    """Test Root Mean Squared Error loss function."""

    def test_rmse_is_sqrt_of_mse(self):
        """Test RMSE equals sqrt(MSE)."""
        from loss_functions import mean_squared_error, root_mean_squared_error

        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.5, 2.5, 3.5, 4.5, 5.5])

        mse = mean_squared_error(y_true, y_pred)
        rmse = root_mean_squared_error(y_true, y_pred)

        assert np.isclose(rmse, np.sqrt(mse))

    def test_rmse_same_units_as_target(self):
        """Test RMSE is in same units as target (unlike MSE)."""
        from loss_functions import root_mean_squared_error

        y_true = np.array([100.0, 200.0, 300.0])
        y_pred = np.array([110.0, 190.0, 310.0])

        rmse = root_mean_squared_error(y_true, y_pred)

        # RMSE should be interpretable in same scale as data
        assert 0 < rmse < 20  # Reasonable error for this scale


class TestRSquared:
    """Test R-squared (coefficient of determination)."""

    def test_r_squared_perfect_prediction(self):
        """Test R-squared is 1 for perfect predictions."""
        from loss_functions import r_squared

        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])

        r2 = r_squared(y_true, y_pred)
        assert np.isclose(r2, 1.0)

    def test_r_squared_mean_prediction(self):
        """Test R-squared is 0 when predicting the mean."""
        from loss_functions import r_squared

        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([3.0, 3.0, 3.0, 3.0, 3.0])  # Mean of y_true

        r2 = r_squared(y_true, y_pred)
        assert np.isclose(r2, 0.0)

    def test_r_squared_range(self):
        """Test R-squared is typically between 0 and 1 for reasonable predictions."""
        from loss_functions import r_squared

        np.random.seed(42)
        X = np.random.randn(100)
        y_true = 2 * X + 1 + 0.1 * np.random.randn(100)  # Linear with noise
        y_pred = 2 * X + 1  # Perfect linear

        r2 = r_squared(y_true, y_pred)
        assert 0.9 < r2 <= 1.0

    def test_r_squared_can_be_negative(self):
        """Test R-squared can be negative for very bad predictions."""
        from loss_functions import r_squared

        y_true = np.array([1.0, 2.0, 3.0])
        y_pred = np.array([100.0, 200.0, 300.0])  # Completely wrong

        r2 = r_squared(y_true, y_pred)
        assert r2 < 0

    def test_r_squared_formula(self):
        """Test R-squared formula: 1 - SS_res/SS_tot."""
        from loss_functions import r_squared

        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.2, 1.8, 3.1, 3.9, 5.2])

        # Manual calculation
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        expected_r2 = 1 - ss_res / ss_tot

        r2 = r_squared(y_true, y_pred)
        assert np.isclose(r2, expected_r2)


class TestMSEGradient:
    """Test gradient of MSE loss function."""

    def test_mse_gradient_shape(self):
        """Test MSE gradient has correct shape."""
        from loss_functions import mse_gradient

        X = np.array([[1, 2], [3, 4], [5, 6]])
        y_true = np.array([1, 2, 3])
        y_pred = np.array([1.1, 2.1, 3.1])

        grad_w, grad_b = mse_gradient(X, y_true, y_pred)

        assert grad_w.shape == (2,)  # Same as number of features
        assert isinstance(grad_b, (float, np.floating))

    def test_mse_gradient_zero_at_optimum(self):
        """Test MSE gradient is zero at optimal point."""
        from loss_functions import mse_gradient

        X = np.array([[1], [2], [3]])
        y_true = np.array([2, 4, 6])  # Perfect linear: y = 2x
        y_pred = np.array([2, 4, 6])

        grad_w, grad_b = mse_gradient(X, y_true, y_pred)

        assert np.allclose(grad_w, 0, atol=1e-10)
        assert np.isclose(grad_b, 0, atol=1e-10)

    def test_mse_gradient_direction(self):
        """Test MSE gradient points toward decreasing loss."""
        from loss_functions import mse_gradient, mean_squared_error

        X = np.array([[1], [2], [3]])
        y_true = np.array([2, 4, 6])
        y_pred = np.array([1, 2, 3])  # Under-predicting

        grad_w, grad_b = mse_gradient(X, y_true, y_pred)

        # Gradient should be negative (need to increase weights)
        # Because we under-predicted, we need to move in negative gradient direction
        assert grad_w[0] < 0

    def test_mse_gradient_vectorized(self):
        """Test MSE gradient uses vectorized computation."""
        from loss_functions import mse_gradient

        # Large input
        X = np.random.randn(10000, 50)
        y_true = np.random.randn(10000)
        y_pred = np.random.randn(10000)

        import time
        start = time.time()
        grad_w, grad_b = mse_gradient(X, y_true, y_pred)
        elapsed = time.time() - start

        assert elapsed < 0.1, "Gradient computation should be vectorized and fast"
