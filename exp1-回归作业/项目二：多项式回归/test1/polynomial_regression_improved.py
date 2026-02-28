import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
from typing import Tuple
import random

# Training parameters
EPOCHS = 10000
LEARNING_RATE = 1e-3
REGULARIZATION = 0.1

mpl.rcParams["font.sans-serif"] = ["SimHei"] # 设置显示中文字体 宋体
mpl.rcParams["axes.unicode_minus"] = False

def load_data(csv_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """Load data from CSV file."""
    data = pd.read_csv(csv_path)
    X = data['Temperature'].values
    Y = data['Ice Cream Sales (units)'].values

    if X.size != Y.size:
        raise ValueError("自变量和因变量个数不同")
    
    SIZE = X.size

    return X, Y

def poly_evaluate(coeffs: np.ndarray, x: float) -> float:
    """Evaluate polynomial at given x value using Horner's method."""
    result = 0.0
    for coeff in reversed(coeffs):
        result = result * x + coeff
    return result

def poly_evaluate_vectorized(coeffs: np.ndarray, x_values: np.ndarray) -> np.ndarray:
    """Evaluate polynomial for multiple x values efficiently."""
    result = np.zeros_like(x_values)
    for i, coeff in enumerate(coeffs):
        result += coeff * (x_values ** i)
    return result

def mse_loss(coeffs: np.ndarray, x: np.ndarray, y: np.ndarray) -> float:
    """Calculate mean squared error loss."""
    predictions = np.array([poly_evaluate(coeffs, xi) for xi in x])
    return np.mean((predictions - y) ** 2) / 2

def gradient_descent_step(coeffs: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    n_samples = len(x)
    n_coeffs = len(coeffs)
    gradients = np.zeros(n_coeffs, dtype=np.float64)

    # 计算梯度
    predictions = np.array([poly_evaluate(coeffs, xi) for xi in x], dtype=np.float64)
    errors = predictions - y
    for j in range(n_coeffs):
        gradients[j] = np.sum(errors * (x ** j))

    # 梯度裁剪
    max_grad_norm = 1e3
    grad_norm = np.linalg.norm(gradients)
    if grad_norm > max_grad_norm:
        gradients = gradients / grad_norm * max_grad_norm

    # 改进正则化：高阶项更强
    regularization_term = REGULARIZATION * coeffs * (np.arange(1, n_coeffs + 1) ** 2)

    update = (gradients + regularization_term) * LEARNING_RATE / n_samples
    return coeffs - update


def plot_results(x: np.ndarray, y: np.ndarray, coeffs: np.ndarray):
    """Plot training data and fitted polynomial."""
    # Generate smooth curve for visualization
    x_smooth = np.linspace(x.min() - 1, x.max() + 1, 400)
    y_smooth = poly_evaluate_vectorized(coeffs, x_smooth)

    plt.figure(figsize=(10, 6))
    plt.scatter(x, y, alpha=0.7, label='Data points')
    plt.plot(x_smooth, y_smooth, 'r-', linewidth=2, label='Fitted polynomial')
    plt.xlabel('Temperature')
    plt.ylabel('Ice Cream Sales (units)')
    plt.title('多项式回归')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def main():
    """Main training function."""
    # Load data
    x, y = load_data("Ice_cream_selling_data.csv")

    # Initialize coefficients (c0 + c1*x + c2*x^2 + c3*x^3)
    coeffs = np.array([0.0, -11.0,1.0,1.0], dtype=np.float64)
    length = len(coeffs)
    BEST_COEFFS = np.zeros(length)
    BEST_LOSS = -1

    print(f"Initial MSE Loss: {mse_loss(coeffs, x, y):.6f}")

    # Training loop
    for epoch in range(EPOCHS):

        coeffs = gradient_descent_step(coeffs, x, y)

        # Print progress every 10000 epochs
        if epoch % 1000 == 0:
            loss = mse_loss(coeffs, x, y)
            if BEST_LOSS == -1 or loss < BEST_LOSS:
                BEST_LOSS = loss
                for i in range (0 , length):
                    BEST_COEFFS[i] = coeffs[i]
            print(f"Epoch {epoch:5d} | MSE Loss: {loss:.6f}")

            


    # Final results
    final_loss = mse_loss(coeffs, x, y)
    print(f"\nFinal coefficients: {coeffs}")
    print(f"Final MSE Loss: {final_loss:.6f}")
    print(f"Best MSE Loss: {BEST_LOSS:.6f}")

    # Plot results
    plot_results(x, y, coeffs)

if __name__ == "__main__":
    main()