"""
Loss Functions Module
=====================
Pure NumPy implementations of loss functions for linear regression.

No sklearn allowed - educational implementation from scratch.

Loss Functions:
- Mean Squared Error (MSE)
- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R-squared (coefficient of determination)

Gradients:
- MSE gradient for gradient descent optimization
"""

import numpy as np


def mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Squared Error.

    MSE = (1/n) * sum((y_true - y_pred)^2)

    Args:
        y_true: Ground truth target values
        y_pred: Predicted values

    Returns:
        MSE value (scalar)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    errors = y_true - y_pred
    return np.mean(errors ** 2)


def mean_absolute_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Mean Absolute Error.

    MAE = (1/n) * sum(|y_true - y_pred|)

    Less sensitive to outliers than MSE.

    Args:
        y_true: Ground truth target values
        y_pred: Predicted values

    Returns:
        MAE value (scalar)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    errors = y_true - y_pred
    return np.mean(np.abs(errors))


def root_mean_squared_error(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate Root Mean Squared Error.

    RMSE = sqrt(MSE)

    Same units as the target variable, making it more interpretable than MSE.

    Args:
        y_true: Ground truth target values
        y_pred: Predicted values

    Returns:
        RMSE value (scalar)
    """
    mse = mean_squared_error(y_true, y_pred)
    return np.sqrt(mse)


def r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate R-squared (coefficient of determination).

    R^2 = 1 - (SS_res / SS_tot)

    Where:
        SS_res = sum((y_true - y_pred)^2)  # Residual sum of squares
        SS_tot = sum((y_true - mean(y_true))^2)  # Total sum of squares

    R^2 = 1: Perfect prediction
    R^2 = 0: Model predicts the mean
    R^2 < 0: Model is worse than predicting the mean

    Args:
        y_true: Ground truth target values
        y_pred: Predicted values

    Returns:
        R-squared value (can be negative for bad models)
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)

    if ss_tot == 0:
        return 1.0 if ss_res == 0 else 0.0

    return 1 - (ss_res / ss_tot)


def mse_gradient(X: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray) -> tuple:
    """
    Calculate gradient of MSE loss with respect to weights and bias.

    For linear regression: y_pred = X @ w + b

    Gradient w.r.t. weights: (2/n) * X.T @ (y_pred - y_true)
    Gradient w.r.t. bias: (2/n) * sum(y_pred - y_true)

    Args:
        X: Feature matrix (n_samples, n_features)
        y_true: Ground truth target values (n_samples,)
        y_pred: Predicted values (n_samples,)

    Returns:
        Tuple of (gradient_weights, gradient_bias)
    """
    X = np.asarray(X)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    n_samples = len(y_true)
    errors = y_pred - y_true

    # Vectorized gradient computation
    # grad_w = (2/n) * X.T @ errors
    grad_weights = (2 / n_samples) * X.T @ errors

    # grad_b = (2/n) * sum(errors)
    grad_bias = (2 / n_samples) * np.sum(errors)

    return grad_weights, grad_bias
