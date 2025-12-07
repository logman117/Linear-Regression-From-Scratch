"""
Regularization Module
=====================
Pure NumPy implementations of regularization techniques.

No sklearn allowed - educational implementation from scratch.

Regularization Types:
- L2 (Ridge): Shrinks weights, prevents overfitting
- L1 (Lasso): Creates sparse weights, feature selection
- Elastic Net: Combination of L1 and L2
"""

import numpy as np


def l2_penalty(weights: np.ndarray, lambda_: float) -> float:
    """
    Calculate L2 regularization penalty (Ridge).

    L2 Penalty = lambda * sum(w^2)

    Args:
        weights: Model weights (n_features,)
        lambda_: Regularization strength

    Returns:
        L2 penalty value (scalar)
    """
    weights = np.asarray(weights)
    return lambda_ * np.sum(weights ** 2)


def l2_gradient(weights: np.ndarray, lambda_: float) -> np.ndarray:
    """
    Calculate gradient of L2 penalty.

    d/dw (lambda * sum(w^2)) = 2 * lambda * w

    Args:
        weights: Model weights (n_features,)
        lambda_: Regularization strength

    Returns:
        Gradient of L2 penalty (n_features,)
    """
    weights = np.asarray(weights)
    return 2 * lambda_ * weights


def l1_penalty(weights: np.ndarray, lambda_: float) -> float:
    """
    Calculate L1 regularization penalty (Lasso).

    L1 Penalty = lambda * sum(|w|)

    Args:
        weights: Model weights (n_features,)
        lambda_: Regularization strength

    Returns:
        L1 penalty value (scalar)
    """
    weights = np.asarray(weights)
    return lambda_ * np.sum(np.abs(weights))


def l1_gradient(weights: np.ndarray, lambda_: float) -> np.ndarray:
    """
    Calculate (sub)gradient of L1 penalty.

    d/dw (lambda * sum(|w|)) = lambda * sign(w)

    Note: The gradient is technically undefined at w=0, but we use 0
    as the subgradient value there.

    Args:
        weights: Model weights (n_features,)
        lambda_: Regularization strength

    Returns:
        (Sub)gradient of L1 penalty (n_features,)
    """
    weights = np.asarray(weights)
    return lambda_ * np.sign(weights)


def elastic_net_penalty(weights: np.ndarray, lambda_: float, l1_ratio: float) -> float:
    """
    Calculate Elastic Net penalty (L1 + L2 combination).

    Elastic Net Penalty = l1_ratio * L1 + (1 - l1_ratio) * L2
                        = lambda * l1_ratio * sum(|w|) + lambda * (1-l1_ratio) * sum(w^2)

    Args:
        weights: Model weights (n_features,)
        lambda_: Overall regularization strength
        l1_ratio: Mix between L1 and L2 (0 = pure L2, 1 = pure L1)

    Returns:
        Elastic Net penalty value (scalar)
    """
    l1_contrib = l1_penalty(weights, lambda_ * l1_ratio)
    l2_contrib = l2_penalty(weights, lambda_ * (1 - l1_ratio))
    return l1_contrib + l2_contrib


def elastic_net_gradient(weights: np.ndarray, lambda_: float, l1_ratio: float) -> np.ndarray:
    """
    Calculate gradient of Elastic Net penalty.

    d/dw (Elastic Net) = l1_ratio * L1_grad + (1 - l1_ratio) * L2_grad

    Args:
        weights: Model weights (n_features,)
        lambda_: Overall regularization strength
        l1_ratio: Mix between L1 and L2 (0 = pure L2, 1 = pure L1)

    Returns:
        Gradient of Elastic Net penalty (n_features,)
    """
    l1_grad = l1_gradient(weights, lambda_ * l1_ratio)
    l2_grad = l2_gradient(weights, lambda_ * (1 - l1_ratio))
    return l1_grad + l2_grad


def get_regularization_penalty(weights: np.ndarray, regularization: str,
                                lambda_: float, l1_ratio: float = 0.5) -> float:
    """
    Get regularization penalty based on regularization type.

    Args:
        weights: Model weights
        regularization: Type of regularization ('l1', 'l2', 'elastic_net', None)
        lambda_: Regularization strength
        l1_ratio: L1 ratio for elastic net

    Returns:
        Regularization penalty (0 if no regularization)
    """
    if regularization is None or lambda_ == 0:
        return 0.0

    if regularization == 'l2':
        return l2_penalty(weights, lambda_)
    elif regularization == 'l1':
        return l1_penalty(weights, lambda_)
    elif regularization == 'elastic_net':
        return elastic_net_penalty(weights, lambda_, l1_ratio)
    else:
        raise ValueError(f"Unknown regularization type: {regularization}")


def get_regularization_gradient(weights: np.ndarray, regularization: str,
                                 lambda_: float, l1_ratio: float = 0.5) -> np.ndarray:
    """
    Get regularization gradient based on regularization type.

    Args:
        weights: Model weights
        regularization: Type of regularization ('l1', 'l2', 'elastic_net', None)
        lambda_: Regularization strength
        l1_ratio: L1 ratio for elastic net

    Returns:
        Regularization gradient (zeros if no regularization)
    """
    if regularization is None or lambda_ == 0:
        return np.zeros_like(weights)

    if regularization == 'l2':
        return l2_gradient(weights, lambda_)
    elif regularization == 'l1':
        return l1_gradient(weights, lambda_)
    elif regularization == 'elastic_net':
        return elastic_net_gradient(weights, lambda_, l1_ratio)
    else:
        raise ValueError(f"Unknown regularization type: {regularization}")
