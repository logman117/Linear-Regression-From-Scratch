"""
Linear Regression From Scratch - Main Script
=============================================
Demonstrates linear regression implementation with:
- Pure NumPy implementation (no sklearn for core algorithms)
- Multiple optimization algorithms
- Regularization techniques
- Bayesian hyperparameter optimization
- Comprehensive visualizations

Author: Portfolio Project
"""

import numpy as np
import matplotlib.pyplot as plt
import os
import sys
import json
from datetime import datetime

# Add src to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from linear_regression import LinearRegression
from loss_functions import mean_squared_error, mean_absolute_error, root_mean_squared_error, r_squared
from regularization import l1_penalty, l2_penalty

# Optional imports
try:
    from bayesian_optimizer import BayesianOptimizer, cross_validate
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False
    print("Note: Optuna not available. Bayesian optimization will be skipped.")


def generate_synthetic_data(
    n_samples: int = 200,
    n_features: int = 5,
    noise_level: float = 0.5,
    random_state: int = 42
) -> tuple:
    """Generate synthetic linear regression data."""
    np.random.seed(random_state)

    # True weights and bias
    true_weights = np.array([3.0, -2.0, 1.5, 0.0, 0.0])[:n_features]
    true_bias = 2.0

    # Generate features
    X = np.random.randn(n_samples, n_features)

    # Generate targets with noise
    y = X @ true_weights + true_bias + np.random.randn(n_samples) * noise_level

    return X, y, true_weights, true_bias


def train_test_split(X, y, test_size=0.2, random_state=42):
    """Simple train/test split."""
    np.random.seed(random_state)
    n_samples = len(y)
    indices = np.random.permutation(n_samples)

    test_count = int(n_samples * test_size)
    test_idx = indices[:test_count]
    train_idx = indices[test_count:]

    return X[train_idx], X[test_idx], y[train_idx], y[test_idx]


def plot_convergence(history: dict, title: str, save_path: str = None):
    """Plot training loss convergence."""
    fig, ax = plt.subplots(figsize=(10, 6))

    iterations = range(1, len(history['loss']) + 1)
    ax.plot(iterations, history['loss'], 'b-', linewidth=2)

    ax.set_xlabel('Iteration', fontsize=12)
    ax.set_ylabel('Loss (MSE)', fontsize=12)
    ax.set_title(title, fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_yscale('log')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_predictions(y_true, y_pred, title: str, save_path: str = None):
    """Plot predicted vs actual values."""
    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(y_true, y_pred, alpha=0.6, edgecolors='k', linewidths=0.5)

    # Perfect prediction line
    min_val = min(y_true.min(), y_pred.min())
    max_val = max(y_true.max(), y_pred.max())
    ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')

    r2 = r_squared(y_true, y_pred)
    ax.set_xlabel('Actual Values', fontsize=12)
    ax.set_ylabel('Predicted Values', fontsize=12)
    ax.set_title(f'{title}\nR-squared: {r2:.4f}', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_residuals(y_true, y_pred, title: str, save_path: str = None):
    """Plot residuals analysis."""
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Residuals vs predicted
    axes[0].scatter(y_pred, residuals, alpha=0.6, edgecolors='k', linewidths=0.5)
    axes[0].axhline(y=0, color='r', linestyle='--', linewidth=2)
    axes[0].set_xlabel('Predicted Values', fontsize=12)
    axes[0].set_ylabel('Residuals', fontsize=12)
    axes[0].set_title('Residuals vs Predicted', fontsize=14)
    axes[0].grid(True, alpha=0.3)

    # Residuals histogram
    axes[1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
    axes[1].axvline(x=0, color='r', linestyle='--', linewidth=2)
    axes[1].set_xlabel('Residual Value', fontsize=12)
    axes[1].set_ylabel('Frequency', fontsize=12)
    axes[1].set_title(f'Residuals Distribution\nMean: {np.mean(residuals):.4f}, Std: {np.std(residuals):.4f}', fontsize=14)
    axes[1].grid(True, alpha=0.3)

    plt.suptitle(title, fontsize=16, y=1.02)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_optimizer_comparison(results: dict, save_path: str = None):
    """Compare different optimizers."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    optimizers = list(results.keys())
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

    # Convergence comparison
    for i, (name, data) in enumerate(results.items()):
        iterations = range(1, len(data['history']['loss']) + 1)
        axes[0].plot(iterations, data['history']['loss'],
                     color=colors[i], linewidth=2, label=name)

    axes[0].set_xlabel('Iteration', fontsize=12)
    axes[0].set_ylabel('Loss (MSE)', fontsize=12)
    axes[0].set_title('Optimizer Convergence Comparison', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    axes[0].set_yscale('log')

    # Final metrics comparison
    metrics = ['train_mse', 'test_mse']
    x = np.arange(len(optimizers))
    width = 0.35

    train_mses = [results[opt]['train_mse'] for opt in optimizers]
    test_mses = [results[opt]['test_mse'] for opt in optimizers]

    bars1 = axes[1].bar(x - width/2, train_mses, width, label='Train MSE', color='steelblue')
    bars2 = axes[1].bar(x + width/2, test_mses, width, label='Test MSE', color='coral')

    axes[1].set_xlabel('Optimizer', fontsize=12)
    axes[1].set_ylabel('MSE', fontsize=12)
    axes[1].set_title('Train vs Test MSE by Optimizer', fontsize=14)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(optimizers)
    axes[1].legend()
    axes[1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_regularization_comparison(results: dict, save_path: str = None):
    """Compare different regularization methods."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    reg_types = list(results.keys())

    # Weight magnitudes
    for i, (name, data) in enumerate(results.items()):
        weights = data['weights']
        axes[0].bar(np.arange(len(weights)) + i*0.2, np.abs(weights),
                    width=0.2, label=name, alpha=0.8)

    axes[0].set_xlabel('Feature Index', fontsize=12)
    axes[0].set_ylabel('|Weight|', fontsize=12)
    axes[0].set_title('Weight Magnitudes by Regularization', fontsize=14)
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Test performance
    test_mses = [results[reg]['test_mse'] for reg in reg_types]
    weight_norms = [np.linalg.norm(results[reg]['weights']) for reg in reg_types]

    x = np.arange(len(reg_types))
    bars = axes[1].bar(x, test_mses, color='steelblue', alpha=0.8)

    axes[1].set_xlabel('Regularization', fontsize=12)
    axes[1].set_ylabel('Test MSE', fontsize=12)
    axes[1].set_title('Test MSE by Regularization Type', fontsize=14)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(reg_types)
    axes[1].grid(True, alpha=0.3, axis='y')

    # Add weight norm annotations
    for i, (bar, norm) in enumerate(zip(bars, weight_norms)):
        axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height(),
                     f'||w||={norm:.2f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def plot_bayesian_optimization(history: dict, save_path: str = None):
    """Plot Bayesian optimization progress."""
    fig, ax = plt.subplots(figsize=(10, 6))

    trials = history['trial']
    values = history['value']
    best_values = history['best_value']

    ax.scatter(trials, values, alpha=0.5, label='Trial MSE', color='steelblue')
    ax.plot(trials, best_values, 'r-', linewidth=2, label='Best MSE so far')

    ax.set_xlabel('Trial', fontsize=12)
    ax.set_ylabel('Cross-validation MSE', fontsize=12)
    ax.set_title('Bayesian Optimization Progress', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved: {save_path}")
    plt.close()


def main():
    """Main execution function."""
    print("=" * 60)
    print("Linear Regression From Scratch")
    print("=" * 60)

    # Create results directory
    results_dir = os.path.join(os.path.dirname(__file__), 'results')
    os.makedirs(results_dir, exist_ok=True)

    # Generate synthetic data
    print("\n1. Generating synthetic data...")
    X, y, true_weights, true_bias = generate_synthetic_data(
        n_samples=500, n_features=5, noise_level=0.5
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

    print(f"   Training samples: {len(y_train)}")
    print(f"   Test samples: {len(y_test)}")
    print(f"   Features: {X.shape[1]}")
    print(f"   True weights: {true_weights}")
    print(f"   True bias: {true_bias}")

    # Compare optimizers
    print("\n2. Comparing optimization algorithms...")
    optimizer_results = {}

    for optimizer in ['batch', 'sgd', 'minibatch', 'momentum']:
        model = LinearRegression(
            learning_rate=0.1,
            optimizer=optimizer,
            batch_size=32,
            momentum=0.9
        )
        history = model.fit(X_train, y_train, max_iterations=500, return_history=True)

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        optimizer_results[optimizer] = {
            'history': history,
            'weights': model.weights.copy(),
            'bias': model.bias,
            'train_mse': mean_squared_error(y_train, train_pred),
            'test_mse': mean_squared_error(y_test, test_pred),
            'r2': r_squared(y_test, test_pred)
        }

        print(f"   {optimizer:12s} - Train MSE: {optimizer_results[optimizer]['train_mse']:.4f}, "
              f"Test MSE: {optimizer_results[optimizer]['test_mse']:.4f}, "
              f"R2: {optimizer_results[optimizer]['r2']:.4f}")

    plot_optimizer_comparison(
        optimizer_results,
        os.path.join(results_dir, 'optimizer_comparison.png')
    )

    # Compare regularization
    print("\n3. Comparing regularization techniques...")
    reg_results = {}

    for reg in [None, 'l1', 'l2', 'elastic_net']:
        reg_name = reg if reg else 'None'
        model = LinearRegression(
            learning_rate=0.1,
            regularization=reg,
            lambda_=0.1,
            l1_ratio=0.5
        )
        model.fit(X_train, y_train, max_iterations=500)

        train_pred = model.predict(X_train)
        test_pred = model.predict(X_test)

        reg_results[reg_name] = {
            'weights': model.weights.copy(),
            'bias': model.bias,
            'train_mse': mean_squared_error(y_train, train_pred),
            'test_mse': mean_squared_error(y_test, test_pred),
            'r2': r_squared(y_test, test_pred)
        }

        print(f"   {reg_name:12s} - Test MSE: {reg_results[reg_name]['test_mse']:.4f}, "
              f"R2: {reg_results[reg_name]['r2']:.4f}, "
              f"||w||: {np.linalg.norm(model.weights):.4f}")

    plot_regularization_comparison(
        reg_results,
        os.path.join(results_dir, 'regularization_comparison.png')
    )

    # Bayesian optimization
    if OPTUNA_AVAILABLE:
        print("\n4. Running Bayesian hyperparameter optimization...")
        n_trials = int(os.environ.get('OPTUNA_TRIALS', 50))

        optimizer = BayesianOptimizer(
            X_train, y_train,
            n_folds=5,
            max_iterations=300,
            random_state=42
        )

        best_params = optimizer.optimize(n_trials=n_trials, verbose=True)

        print(f"\n   Best hyperparameters:")
        for key, value in best_params.items():
            print(f"      {key}: {value}")

        print(f"\n   Best CV MSE: {optimizer.best_score:.4f}")

        # Train with best params
        best_model = optimizer.get_best_model()
        best_model.fit(X_train, y_train, max_iterations=500)

        train_pred = best_model.predict(X_train)
        test_pred = best_model.predict(X_test)

        best_train_mse = mean_squared_error(y_train, train_pred)
        best_test_mse = mean_squared_error(y_test, test_pred)
        best_r2 = r_squared(y_test, test_pred)

        print(f"\n   Optimized model performance:")
        print(f"      Train MSE: {best_train_mse:.4f}")
        print(f"      Test MSE: {best_test_mse:.4f}")
        print(f"      R-squared: {best_r2:.4f}")

        # Plot optimization progress
        opt_history = optimizer.get_optimization_history()
        plot_bayesian_optimization(
            opt_history,
            os.path.join(results_dir, 'bayesian_optimization.png')
        )

        # Use best model for final visualizations
        final_model = best_model
        final_test_pred = test_pred
    else:
        print("\n4. Skipping Bayesian optimization (Optuna not installed)")
        # Use batch gradient descent as default
        final_model = LinearRegression(learning_rate=0.1, regularization='l2', lambda_=0.1)
        history = final_model.fit(X_train, y_train, max_iterations=500, return_history=True)
        final_test_pred = final_model.predict(X_test)

        best_params = final_model.get_params()
        best_test_mse = mean_squared_error(y_test, final_test_pred)
        best_r2 = r_squared(y_test, final_test_pred)

    # Final visualizations
    print("\n5. Generating final visualizations...")

    # Convergence plot for final model
    final_history = final_model.fit(X_train, y_train, max_iterations=500, return_history=True)
    plot_convergence(
        final_history,
        'Training Convergence (Optimized Model)',
        os.path.join(results_dir, 'convergence.png')
    )

    # Predictions plot
    final_test_pred = final_model.predict(X_test)
    plot_predictions(
        y_test, final_test_pred,
        'Predicted vs Actual',
        os.path.join(results_dir, 'predictions.png')
    )

    # Residuals plot
    plot_residuals(
        y_test, final_test_pred,
        'Residuals Analysis',
        os.path.join(results_dir, 'residuals.png')
    )

    # Save results
    results_summary = {
        'timestamp': datetime.now().isoformat(),
        'data': {
            'n_train': len(y_train),
            'n_test': len(y_test),
            'n_features': X.shape[1],
            'true_weights': true_weights.tolist(),
            'true_bias': true_bias
        },
        'best_params': {k: v if not isinstance(v, np.ndarray) else v.tolist()
                        for k, v in best_params.items()},
        'performance': {
            'test_mse': float(best_test_mse),
            'test_r2': float(best_r2)
        },
        'learned_weights': final_model.weights.tolist(),
        'learned_bias': float(final_model.bias)
    }

    with open(os.path.join(results_dir, 'results.json'), 'w') as f:
        json.dump(results_summary, f, indent=2)

    print(f"\n   Results saved to: {results_dir}")

    # Summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Test MSE: {best_test_mse:.4f}")
    print(f"Test R-squared: {best_r2:.4f}")
    print(f"\nLearned weights vs True weights:")
    for i, (learned, true) in enumerate(zip(final_model.weights, true_weights)):
        print(f"  w{i}: {learned:.4f} (true: {true:.4f})")
    print(f"  bias: {final_model.bias:.4f} (true: {true_bias:.4f})")

    print("\n" + "=" * 60)
    print("All tasks completed successfully!")
    print("=" * 60)


if __name__ == "__main__":
    main()
