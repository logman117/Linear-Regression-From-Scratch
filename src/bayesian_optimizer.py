"""
Bayesian Optimization for Linear Regression Hyperparameters
============================================================
Uses Optuna for Bayesian optimization of hyperparameters.

Optimizes:
- Learning rate
- Regularization type and strength
- Optimizer type
- Batch size (for minibatch)
- Momentum (for momentum optimizer)
"""

import numpy as np
from typing import Dict, Any, Optional, Tuple

try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

from linear_regression import LinearRegression
from loss_functions import mean_squared_error, r_squared


def cross_validate(
    model: LinearRegression,
    X: np.ndarray,
    y: np.ndarray,
    n_folds: int = 5,
    max_iterations: int = 500
) -> Tuple[float, float]:
    """
    Perform k-fold cross-validation.

    Returns:
        Tuple of (mean_mse, std_mse)
    """
    n_samples = len(y)
    fold_size = n_samples // n_folds
    indices = np.arange(n_samples)
    np.random.shuffle(indices)

    mse_scores = []

    for i in range(n_folds):
        # Create train/val split
        val_start = i * fold_size
        val_end = val_start + fold_size if i < n_folds - 1 else n_samples

        val_idx = indices[val_start:val_end]
        train_idx = np.concatenate([indices[:val_start], indices[val_end:]])

        X_train, X_val = X[train_idx], X[val_idx]
        y_train, y_val = y[train_idx], y[val_idx]

        # Clone model params and fit
        model_clone = LinearRegression(**model.get_params())
        model_clone.fit(X_train, y_train, max_iterations=max_iterations)

        # Evaluate
        y_pred = model_clone.predict(X_val)
        mse = mean_squared_error(y_val, y_pred)
        mse_scores.append(mse)

    return np.mean(mse_scores), np.std(mse_scores)


class BayesianOptimizer:
    """
    Bayesian optimization for LinearRegression hyperparameters.

    Uses Optuna's TPE (Tree-structured Parzen Estimator) sampler.
    """

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n_folds: int = 5,
        max_iterations: int = 500,
        random_state: Optional[int] = None
    ):
        if not OPTUNA_AVAILABLE:
            raise ImportError(
                "Optuna is required for Bayesian optimization. "
                "Install with: pip install optuna"
            )

        self.X = np.asarray(X)
        self.y = np.asarray(y)
        self.n_folds = n_folds
        self.max_iterations = max_iterations
        self.random_state = random_state

        self.best_params: Optional[Dict[str, Any]] = None
        self.best_score: Optional[float] = None
        self.study: Optional[optuna.Study] = None

    def _objective(self, trial: optuna.Trial) -> float:
        """Optuna objective function."""
        # Sample hyperparameters
        learning_rate = trial.suggest_float('learning_rate', 1e-4, 1.0, log=True)

        regularization = trial.suggest_categorical(
            'regularization', [None, 'l1', 'l2', 'elastic_net']
        )

        lambda_ = 0.0
        l1_ratio = 0.5
        if regularization is not None:
            lambda_ = trial.suggest_float('lambda_', 1e-5, 10.0, log=True)
            if regularization == 'elastic_net':
                l1_ratio = trial.suggest_float('l1_ratio', 0.0, 1.0)

        optimizer = trial.suggest_categorical(
            'optimizer', ['batch', 'sgd', 'minibatch', 'momentum']
        )

        batch_size = 32
        momentum = 0.9
        if optimizer == 'minibatch':
            batch_size = trial.suggest_int('batch_size', 8, 128)
        elif optimizer == 'momentum':
            momentum = trial.suggest_float('momentum', 0.5, 0.99)

        init_method = trial.suggest_categorical(
            'init_method', ['zeros', 'random', 'xavier']
        )

        # Create model
        model = LinearRegression(
            learning_rate=learning_rate,
            regularization=regularization,
            lambda_=lambda_,
            l1_ratio=l1_ratio,
            optimizer=optimizer,
            batch_size=batch_size,
            momentum=momentum,
            init_method=init_method,
            random_state=self.random_state
        )

        # Cross-validate
        mean_mse, _ = cross_validate(
            model, self.X, self.y,
            n_folds=self.n_folds,
            max_iterations=self.max_iterations
        )

        return mean_mse

    def optimize(
        self,
        n_trials: int = 100,
        timeout: Optional[int] = None,
        verbose: bool = True
    ) -> Dict[str, Any]:
        """
        Run Bayesian optimization.

        Parameters
        ----------
        n_trials : int
            Number of optimization trials
        timeout : int, optional
            Maximum time in seconds
        verbose : bool
            Whether to show progress

        Returns
        -------
        best_params : dict
            Best hyperparameters found
        """
        sampler = TPESampler(seed=self.random_state)

        self.study = optuna.create_study(
            direction='minimize',
            sampler=sampler
        )

        # Suppress Optuna logging if not verbose
        if not verbose:
            optuna.logging.set_verbosity(optuna.logging.WARNING)

        self.study.optimize(
            self._objective,
            n_trials=n_trials,
            timeout=timeout,
            show_progress_bar=verbose
        )

        self.best_params = self.study.best_params
        self.best_score = self.study.best_value

        # Fill in defaults for conditional params
        if self.best_params.get('regularization') is None:
            self.best_params['lambda_'] = 0.0
            self.best_params['l1_ratio'] = 0.5
        elif 'l1_ratio' not in self.best_params:
            self.best_params['l1_ratio'] = 0.5

        if self.best_params.get('optimizer') != 'minibatch':
            self.best_params['batch_size'] = 32
        if self.best_params.get('optimizer') != 'momentum':
            self.best_params['momentum'] = 0.9

        return self.best_params

    def get_best_model(self) -> LinearRegression:
        """
        Get a LinearRegression model with the best hyperparameters.

        Returns
        -------
        model : LinearRegression
            Model initialized with best hyperparameters
        """
        if self.best_params is None:
            raise ValueError("Must run optimize() first")

        return LinearRegression(
            learning_rate=self.best_params['learning_rate'],
            regularization=self.best_params['regularization'],
            lambda_=self.best_params['lambda_'],
            l1_ratio=self.best_params['l1_ratio'],
            optimizer=self.best_params['optimizer'],
            batch_size=self.best_params['batch_size'],
            momentum=self.best_params['momentum'],
            init_method=self.best_params['init_method'],
            random_state=self.random_state
        )

    def get_optimization_history(self) -> Dict[str, list]:
        """
        Get optimization history for visualization.

        Returns
        -------
        history : dict
            Dictionary with 'trial', 'value', 'best_value' lists
        """
        if self.study is None:
            raise ValueError("Must run optimize() first")

        trials = []
        values = []
        best_values = []

        best_so_far = float('inf')
        for trial in self.study.trials:
            if trial.value is not None:
                trials.append(trial.number)
                values.append(trial.value)
                best_so_far = min(best_so_far, trial.value)
                best_values.append(best_so_far)

        return {
            'trial': trials,
            'value': values,
            'best_value': best_values
        }
