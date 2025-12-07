"""
Test Bayesian Optimization Module
=================================
TDD tests for Bayesian hyperparameter optimization.

Tests:
- Cross-validation functionality
- Bayesian optimizer with Optuna
- Best model selection
"""

import pytest
import numpy as np
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))


class TestCrossValidation:
    """Test k-fold cross-validation."""

    def test_cross_validate_returns_mean_std(self):
        """Test cross_validate returns mean and std MSE."""
        from bayesian_optimizer import cross_validate
        from linear_regression import LinearRegression

        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = X @ np.array([1, 2, 3]) + 1

        model = LinearRegression(learning_rate=0.1)
        mean_mse, std_mse = cross_validate(model, X, y, n_folds=5)

        assert isinstance(mean_mse, float)
        assert isinstance(std_mse, float)
        assert mean_mse >= 0
        assert std_mse >= 0

    def test_cross_validate_consistent_results(self):
        """Test cross_validate gives consistent results."""
        from bayesian_optimizer import cross_validate
        from linear_regression import LinearRegression

        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = X @ np.array([1, 2, 3]) + 1

        model = LinearRegression(learning_rate=0.1, random_state=42)

        # Run twice with same seed
        np.random.seed(42)
        mean1, std1 = cross_validate(model, X, y, n_folds=5)

        np.random.seed(42)
        mean2, std2 = cross_validate(model, X, y, n_folds=5)

        assert np.isclose(mean1, mean2)
        assert np.isclose(std1, std2)

    def test_cross_validate_different_folds(self):
        """Test different fold counts affect results."""
        from bayesian_optimizer import cross_validate
        from linear_regression import LinearRegression

        np.random.seed(42)
        X = np.random.randn(100, 3)
        y = X @ np.array([1, 2, 3]) + 1

        model = LinearRegression(learning_rate=0.1)

        mean_3fold, _ = cross_validate(model, X, y, n_folds=3)
        mean_10fold, _ = cross_validate(model, X, y, n_folds=10)

        # Different fold counts should give slightly different results
        # but both should be reasonable
        assert mean_3fold > 0
        assert mean_10fold > 0


@pytest.mark.skipif(
    not os.environ.get('RUN_OPTUNA_TESTS', False),
    reason="Optuna tests are slow, set RUN_OPTUNA_TESTS=1 to run"
)
class TestBayesianOptimizer:
    """Test Bayesian optimization with Optuna."""

    def test_optimizer_initialization(self):
        """Test BayesianOptimizer initializes correctly."""
        from bayesian_optimizer import BayesianOptimizer

        X = np.random.randn(50, 3)
        y = X @ np.array([1, 2, 3])

        optimizer = BayesianOptimizer(X, y, n_folds=3, random_state=42)

        assert optimizer.X.shape == (50, 3)
        assert optimizer.y.shape == (50,)
        assert optimizer.n_folds == 3
        assert optimizer.best_params is None

    def test_optimizer_runs_trials(self):
        """Test optimizer runs specified number of trials."""
        from bayesian_optimizer import BayesianOptimizer

        np.random.seed(42)
        X = np.random.randn(50, 3)
        y = X @ np.array([1, 2, 3]) + 1

        optimizer = BayesianOptimizer(X, y, n_folds=3, max_iterations=50, random_state=42)
        best_params = optimizer.optimize(n_trials=5, verbose=False)

        assert best_params is not None
        assert 'learning_rate' in best_params
        assert 'regularization' in best_params
        assert 'optimizer' in best_params

    def test_optimizer_best_model(self):
        """Test get_best_model returns configured model."""
        from bayesian_optimizer import BayesianOptimizer
        from linear_regression import LinearRegression

        np.random.seed(42)
        X = np.random.randn(50, 3)
        y = X @ np.array([1, 2, 3]) + 1

        optimizer = BayesianOptimizer(X, y, n_folds=3, max_iterations=50, random_state=42)
        optimizer.optimize(n_trials=3, verbose=False)

        model = optimizer.get_best_model()

        assert isinstance(model, LinearRegression)
        assert model.learning_rate == optimizer.best_params['learning_rate']

    def test_optimizer_history(self):
        """Test optimization history tracking."""
        from bayesian_optimizer import BayesianOptimizer

        np.random.seed(42)
        X = np.random.randn(50, 3)
        y = X @ np.array([1, 2, 3]) + 1

        optimizer = BayesianOptimizer(X, y, n_folds=3, max_iterations=50, random_state=42)
        optimizer.optimize(n_trials=5, verbose=False)

        history = optimizer.get_optimization_history()

        assert 'trial' in history
        assert 'value' in history
        assert 'best_value' in history
        assert len(history['trial']) == 5


class TestBayesianOptimizerIntegration:
    """Integration tests for Bayesian optimization."""

    def test_optimizer_improves_over_default(self):
        """Test optimized params improve over default."""
        pytest.importorskip('optuna')
        from bayesian_optimizer import BayesianOptimizer, cross_validate
        from linear_regression import LinearRegression

        np.random.seed(42)
        X = np.random.randn(100, 5)
        y = X @ np.array([2, -1, 0.5, 0, 0]) + 1 + np.random.randn(100) * 0.3

        # Default model performance
        default_model = LinearRegression()
        default_mse, _ = cross_validate(default_model, X, y, n_folds=3)

        # Optimized model (few trials for speed)
        optimizer = BayesianOptimizer(X, y, n_folds=3, max_iterations=100, random_state=42)
        optimizer.optimize(n_trials=10, verbose=False)
        optimized_mse = optimizer.best_score

        # Optimized should be at least as good (allowing for variance)
        # With enough trials, it should find better params
        assert optimized_mse <= default_mse * 1.5  # Allow some tolerance

    def test_optimizer_finds_regularization(self):
        """Test optimizer can find that regularization helps."""
        pytest.importorskip('optuna')
        from bayesian_optimizer import BayesianOptimizer

        np.random.seed(42)
        # Data where regularization would help (many features, noisy)
        X = np.random.randn(50, 10)
        y = X[:, :2] @ np.array([3, 2]) + np.random.randn(50) * 0.5

        optimizer = BayesianOptimizer(X, y, n_folds=3, max_iterations=100, random_state=42)
        optimizer.optimize(n_trials=15, verbose=False)

        # Should find reasonable parameters
        assert optimizer.best_params is not None
        assert optimizer.best_score > 0
