"""
Linear Regression From Scratch
==============================
Pure NumPy implementation of linear regression with gradient descent.

No sklearn allowed - educational implementation from scratch.

Features:
- Multiple optimization algorithms (Batch GD, SGD, Mini-batch, Momentum)
- L1, L2, and Elastic Net regularization
- Multiple weight initialization strategies
- Training history tracking
- Early stopping

Hypothesis: y = X @ w + b (vectorized)
"""

import numpy as np
from typing import Optional, Dict, List, Literal

from loss_functions import mean_squared_error, mse_gradient
from regularization import get_regularization_penalty, get_regularization_gradient


class LinearRegression:
    """
    Linear Regression implemented from scratch using NumPy.

    Parameters
    ----------
    learning_rate : float, default=0.01
        Step size for gradient descent

    regularization : str or None, default=None
        Type of regularization ('l1', 'l2', 'elastic_net', or None)

    lambda_ : float, default=0.01
        Regularization strength

    l1_ratio : float, default=0.5
        L1/L2 mix for elastic net (0=pure L2, 1=pure L1)

    optimizer : str, default='batch'
        Optimization algorithm ('batch', 'sgd', 'minibatch', 'momentum')

    batch_size : int, default=32
        Batch size for mini-batch gradient descent

    momentum : float, default=0.9
        Momentum coefficient for momentum optimizer

    tolerance : float, default=1e-6
        Convergence tolerance for early stopping

    init_method : str, default='zeros'
        Weight initialization method ('zeros', 'random', 'xavier')

    random_state : int or None, default=None
        Random seed for reproducibility
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        regularization: Optional[Literal['l1', 'l2', 'elastic_net']] = None,
        lambda_: float = 0.01,
        l1_ratio: float = 0.5,
        optimizer: Literal['batch', 'sgd', 'minibatch', 'momentum'] = 'batch',
        batch_size: int = 32,
        momentum: float = 0.9,
        tolerance: float = 1e-6,
        init_method: Literal['zeros', 'random', 'xavier'] = 'zeros',
        random_state: Optional[int] = None
    ):
        self.learning_rate = learning_rate
        self.regularization = regularization
        self.lambda_ = lambda_
        self.l1_ratio = l1_ratio
        self.optimizer = optimizer
        self.batch_size = batch_size
        self.momentum = momentum
        self.tolerance = tolerance
        self.init_method = init_method
        self.random_state = random_state

        # Model parameters (set during fit)
        self.weights: Optional[np.ndarray] = None
        self.bias: Optional[float] = None
        self.n_features_: Optional[int] = None

        # Momentum velocity (for momentum optimizer)
        self._velocity_w: Optional[np.ndarray] = None
        self._velocity_b: float = 0.0

    def _initialize_weights(self, n_features: int) -> None:
        """Initialize weights based on chosen method."""
        if self.random_state is not None:
            np.random.seed(self.random_state)

        if self.init_method == 'zeros':
            self.weights = np.zeros(n_features)
            self.bias = 0.0

        elif self.init_method == 'random':
            self.weights = np.random.randn(n_features) * 0.01
            self.bias = np.random.randn() * 0.01

        elif self.init_method == 'xavier':
            # Xavier/Glorot initialization
            std = np.sqrt(2.0 / (n_features + 1))
            self.weights = np.random.randn(n_features) * std
            self.bias = 0.0

        else:
            raise ValueError(f"Unknown init_method: {self.init_method}")

        # Initialize velocity for momentum
        self._velocity_w = np.zeros(n_features)
        self._velocity_b = 0.0

        self.n_features_ = n_features

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Make predictions using the linear hypothesis.

        y = X @ w + b

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Feature matrix

        Returns
        -------
        y_pred : np.ndarray of shape (n_samples,)
            Predicted values
        """
        X = np.asarray(X)

        if self.weights is None or self.bias is None:
            raise ValueError("Model not fitted. Call fit() before predict().")

        # If weights were set manually (not via fit), infer n_features
        if self.n_features_ is None:
            self.n_features_ = len(self.weights)

        if X.shape[1] != self.n_features_:
            raise ValueError(
                f"X has {X.shape[1]} features, but model was trained with {self.n_features_}"
            )

        return X @ self.weights + self.bias

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        max_iterations: int = 1000,
        return_history: bool = False
    ) -> Optional[Dict]:
        """
        Fit the linear regression model using gradient descent.

        Parameters
        ----------
        X : np.ndarray of shape (n_samples, n_features)
            Training feature matrix

        y : np.ndarray of shape (n_samples,)
            Training target values

        max_iterations : int, default=1000
            Maximum number of iterations

        return_history : bool, default=False
            Whether to return training history

        Returns
        -------
        history : dict or None
            Training history if return_history=True, else None
        """
        X = np.asarray(X)
        y = np.asarray(y)

        n_samples, n_features = X.shape
        self._initialize_weights(n_features)

        # Training history
        history = {
            'loss': [],
            'weights': []
        } if return_history else None

        prev_loss = float('inf')

        for iteration in range(max_iterations):
            # Compute predictions
            y_pred = self.predict(X)

            # Compute loss
            loss = mean_squared_error(y, y_pred)
            reg_penalty = get_regularization_penalty(
                self.weights, self.regularization, self.lambda_, self.l1_ratio
            )
            total_loss = loss + reg_penalty

            # Record history
            if return_history:
                history['loss'].append(total_loss)
                history['weights'].append(self.weights.copy())

            # Check for convergence
            if abs(prev_loss - total_loss) < self.tolerance:
                break

            prev_loss = total_loss

            # Compute gradients and update weights
            if self.optimizer == 'batch':
                self._batch_gradient_descent(X, y, y_pred)

            elif self.optimizer == 'sgd':
                self._stochastic_gradient_descent(X, y)

            elif self.optimizer == 'minibatch':
                self._minibatch_gradient_descent(X, y)

            elif self.optimizer == 'momentum':
                self._momentum_gradient_descent(X, y, y_pred)

            else:
                raise ValueError(f"Unknown optimizer: {self.optimizer}")

        return history

    def _batch_gradient_descent(
        self,
        X: np.ndarray,
        y: np.ndarray,
        y_pred: np.ndarray
    ) -> None:
        """Perform one batch gradient descent update."""
        # Compute MSE gradient
        grad_w, grad_b = mse_gradient(X, y, y_pred)

        # Add regularization gradient
        reg_grad = get_regularization_gradient(
            self.weights, self.regularization, self.lambda_, self.l1_ratio
        )
        grad_w = grad_w + reg_grad

        # Update weights
        self.weights = self.weights - self.learning_rate * grad_w
        self.bias = self.bias - self.learning_rate * grad_b

    def _stochastic_gradient_descent(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> None:
        """Perform one SGD update (random single sample)."""
        n_samples = len(y)
        idx = np.random.randint(0, n_samples)

        X_sample = X[idx:idx+1]
        y_sample = y[idx:idx+1]
        y_pred = self.predict(X_sample)

        grad_w, grad_b = mse_gradient(X_sample, y_sample, y_pred)

        reg_grad = get_regularization_gradient(
            self.weights, self.regularization, self.lambda_, self.l1_ratio
        )
        grad_w = grad_w + reg_grad

        self.weights = self.weights - self.learning_rate * grad_w
        self.bias = self.bias - self.learning_rate * grad_b

    def _minibatch_gradient_descent(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> None:
        """Perform one mini-batch gradient descent update."""
        n_samples = len(y)
        indices = np.random.choice(n_samples, min(self.batch_size, n_samples), replace=False)

        X_batch = X[indices]
        y_batch = y[indices]
        y_pred = self.predict(X_batch)

        grad_w, grad_b = mse_gradient(X_batch, y_batch, y_pred)

        reg_grad = get_regularization_gradient(
            self.weights, self.regularization, self.lambda_, self.l1_ratio
        )
        grad_w = grad_w + reg_grad

        self.weights = self.weights - self.learning_rate * grad_w
        self.bias = self.bias - self.learning_rate * grad_b

    def _momentum_gradient_descent(
        self,
        X: np.ndarray,
        y: np.ndarray,
        y_pred: np.ndarray
    ) -> None:
        """Perform one momentum gradient descent update."""
        # Compute gradient
        grad_w, grad_b = mse_gradient(X, y, y_pred)

        reg_grad = get_regularization_gradient(
            self.weights, self.regularization, self.lambda_, self.l1_ratio
        )
        grad_w = grad_w + reg_grad

        # Update velocity
        self._velocity_w = self.momentum * self._velocity_w - self.learning_rate * grad_w
        self._velocity_b = self.momentum * self._velocity_b - self.learning_rate * grad_b

        # Update weights
        self.weights = self.weights + self._velocity_w
        self.bias = self.bias + self._velocity_b

    def set_params(self, **params) -> 'LinearRegression':
        """Set parameters (sklearn-compatible interface)."""
        for key, value in params.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                raise ValueError(f"Unknown parameter: {key}")
        return self

    def get_params(self, deep: bool = True) -> Dict:
        """Get parameters (sklearn-compatible interface)."""
        return {
            'learning_rate': self.learning_rate,
            'regularization': self.regularization,
            'lambda_': self.lambda_,
            'l1_ratio': self.l1_ratio,
            'optimizer': self.optimizer,
            'batch_size': self.batch_size,
            'momentum': self.momentum,
            'tolerance': self.tolerance,
            'init_method': self.init_method,
            'random_state': self.random_state
        }

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """
        Calculate R-squared score.

        Parameters
        ----------
        X : np.ndarray
            Feature matrix
        y : np.ndarray
            Target values

        Returns
        -------
        r2 : float
            R-squared score
        """
        from loss_functions import r_squared
        y_pred = self.predict(X)
        return r_squared(y, y_pred)
