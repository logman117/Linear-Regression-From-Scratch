# Build Your Own Linear Regression

Implementing linear regression from scratch using only NumPy to deeply understand gradient descent and the mathematics behind machine learning.

---

## Development Philosophy

### Test-Driven Development (TDD)
- Tests written FIRST in `tests/` directory
- RED -> GREEN -> REFACTOR cycle
- Minimum 80% code coverage

### Bayesian Hyperparameter Optimization
- Learning rate optimization with Optuna
- Convergence analysis
- Regularization parameter tuning

### Hardware Optimization
- **GPU**: RTX 5090 FE - N/A (educational NumPy implementation)
- **CPU**: Intel Core Ultra 9 285K - Vectorized NumPy operations

---

## Project Overview

Build a complete linear regression implementation from scratch:
- Hypothesis function: y = mx + b (or y = Xw for multivariate)
- Mean Squared Error (MSE) loss function
- Gradient Descent optimization
- Regularization (L1/L2)

### Why This Project Matters

Understanding the math behind ML algorithms is crucial for:
- Debugging complex models
- Choosing appropriate algorithms
- Interview preparation
- Building custom solutions

---

## Hardware Optimization

### CPU Optimization (Ultra 9 285K)

```python
import numpy as np

# NumPy automatically uses optimized BLAS libraries
# Vectorized operations use multiple cores

# Vectorized gradient computation (FAST)
gradient = (2/n) * X.T @ (X @ weights - y)

# Loop-based gradient (SLOW - avoid!)
for i in range(n):
    gradient += x[i] * (prediction[i] - y[i])
```

### Performance Tips
- Use vectorized operations (no Python loops)
- Leverage NumPy's BLAS backend (Intel MKL on Windows)
- Pre-allocate arrays for gradient history

---

## Project Structure

```
02_linear_regression_from_scratch/
|-- tests/
|   |-- __init__.py
|   |-- test_hypothesis.py
|   |-- test_loss_functions.py
|   |-- test_gradient_descent.py
|   |-- test_regularization.py
|   +-- test_bayesian_optimizer.py
|-- src/
|   |-- __init__.py
|   |-- linear_regression.py
|   |-- loss_functions.py
|   |-- regularization.py
|   +-- bayesian_optimizer.py
|-- results/                        (gitignored)
|-- .gitignore
|-- LICENSE
|-- README.md
|-- requirements.txt
+-- main.py
```

---

## Getting Started

```bash
cd 02_linear_regression_from_scratch
pip install -r requirements.txt

# Run tests first (TDD!)
pytest tests/ -v

# Run the project
python main.py
```

---

## Expected Results

| Metric | Target |
|--------|--------|
| R-squared | > 0.95 |
| MSE convergence | < 1000 iterations |
| Test coverage | > 80% |

---

## Skills Demonstrated

- Linear algebra fundamentals
- Gradient descent optimization
- Loss function design
- Regularization techniques
- Vectorized NumPy programming
- Test-driven development

---

## Overfitting Prevention

### Required Tests
- Train/test MSE gap < 15%
- Cross-validation variance < 10%
- Learning curve convergence analysis
- Regularization parameter sensitivity tests

### Key Checks
```python
# Train/test gap check
train_mse = mean_squared_error(y_train, model.predict(X_train))
test_mse = mean_squared_error(y_test, model.predict(X_test))
gap = (test_mse - train_mse) / train_mse
assert gap < 0.15, f"Overfitting: train_mse={train_mse:.2f}, test_mse={test_mse:.2f}"

# Regularization prevents overfitting
l2_model = LinearRegression(regularization='l2', lambda_=0.1)
assert l2_gap <= unregularized_gap, "Regularization should reduce overfitting"
```

---

## Author

Logan - AI/ML Engineer

---

## Status: COMPLETE
- 70 tests (66 passing, 4 skipped - Optuna integration tests)
