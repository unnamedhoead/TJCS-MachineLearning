import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import pandas as pd
from typing import Tuple, List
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

def split_data_k_fold(x: np.ndarray, y: np.ndarray, k: int = 7) -> List[Tuple]:
    """Split data into k folds for cross-validation."""
    n = len(x)
    indices = np.random.permutation(n)
    fold_size = n // k
    folds = []
    
    for i in range(k):
        start = i * fold_size
        end = (i + 1) * fold_size if i < k - 1 else n
        test_indices = indices[start:end]
        train_indices = np.concatenate([indices[:start], indices[end:]])
        
        x_train, y_train = x[train_indices], y[train_indices]
        x_test, y_test = x[test_indices], y[test_indices]
        
        folds.append((x_train, y_train, x_test, y_test, train_indices, test_indices))
    
    return folds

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

def train_model(x_train: np.ndarray, y_train: np.ndarray, degree: int = 3) -> np.ndarray:
    """Train polynomial regression model using gradient descent."""
    # Initialize coefficients (c0 + c1*x + c2*x^2 + c3*x^3)
    coeffs = np.array([0.0, -11.0, 1.0, 1.0], dtype=np.float64)
    
    # If degree is different, adjust coefficients
    if len(coeffs) != degree + 1:
        coeffs = np.zeros(degree + 1, dtype=np.float64)
        coeffs[1] = -11.0  # Initialize with some reasonable values
    
    best_coeffs = coeffs.copy()
    best_loss = float('inf')
    
    # Training loop
    for epoch in range(EPOCHS):
        coeffs = gradient_descent_step(coeffs, x_train, y_train)
        
        # Track best coefficients
        if epoch % 1000 == 0:
            loss = mse_loss(coeffs, x_train, y_train)
            if loss < best_loss:
                best_loss = loss
                best_coeffs = coeffs.copy()
    
    return best_coeffs

def plot_fold_result(x_all: np.ndarray, y_all: np.ndarray, 
                    x_train: np.ndarray, y_train: np.ndarray,
                    x_test: np.ndarray, y_test: np.ndarray,
                    coeffs: np.ndarray, fold_idx: int):
    """Plot results for a single fold with different colors for train/test points."""
    # Generate smooth curve for visualization
    x_smooth = np.linspace(x_all.min() - 1, x_all.max() + 1, 400)
    y_smooth = poly_evaluate_vectorized(coeffs, x_smooth)

    plt.figure(figsize=(12, 8))
    
    # Plot all data points in light gray for reference
    plt.scatter(x_all, y_all, alpha=0.2, color='gray', s=20, label='所有数据点')
    
    # Plot training points in blue
    plt.scatter(x_train, y_train, alpha=0.8, color='blue', s=50, 
               label=f'训练集 ({len(x_train)}个点)', marker='o')
    
    # Plot test points in red
    plt.scatter(x_test, y_test, alpha=0.8, color='red', s=80, 
               label=f'测试集 ({len(x_test)}个点)', marker='s', edgecolors='black')
    
    # Plot fitted curve
    plt.plot(x_smooth, y_smooth, 'g-', linewidth=3, label='拟合多项式曲线')
    
    plt.xlabel('温度 (Temperature)')
    plt.ylabel('冰淇淋销量 (Ice Cream Sales)')
    plt.title(f'第 {fold_idx + 1} 折交叉验证 - 训练集和测试集分布')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Add text box with coefficients
    coeff_text = "多项式系数:\n"
    for i, coeff in enumerate(coeffs):
        coeff_text += f"c{i} = {coeff:.4f}\n"
    
    plt.annotate(coeff_text, xy=(0.02, 0.98), xycoords='axes fraction',
                bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="gray", alpha=0.8),
                verticalalignment='top', fontsize=10)
    
    plt.tight_layout()
    plt.show()

def plot_comparison_all_folds(x_all: np.ndarray, y_all: np.ndarray, folds: List[Tuple]):
    """Plot comparison of all folds showing train/test splits."""
    fig, axes = plt.subplots(2, 4, figsize=(20, 10))
    axes = axes.flatten()
    
    # Colors for different folds
    fold_colors = ["#000000", "#000000",  "#000000",  "#000000", 
                   "#000000", "#000000",  "#000000",  "#000000"]
    
    for i in range(7):
        if i < len(folds):
            x_train, y_train, x_test, y_test, train_indices, test_indices = folds[i]
            
            # Plot all data in light gray
            axes[i].scatter(x_all, y_all, alpha=0.2, color='gray', s=20)
            
            # Plot training points
            axes[i].scatter(x_train, y_train, alpha=0.8, color=fold_colors[i], 
                          s=40, label='训练集', marker='o')
            
            # Plot test points
            axes[i].scatter(x_test, y_test, alpha=0.8, color=fold_colors[i], 
                          s=60, label='测试集', marker='s', edgecolors='black', linewidth=2)
            
            axes[i].set_xlabel('温度 (Temperature)')
            axes[i].set_ylabel('冰淇淋销量 (Ice Cream Sales)')
            axes[i].set_title(f'第 {i+1} 折数据划分')
            axes[i].legend()
            axes[i].grid(True, alpha=0.3)
        else:
            axes[i].axis('off')
    
    # Use the last subplot for overall information
    axes[7].axis('off')
    info_text = "七折交叉验证数据划分\n\n"
    info_text += "• 每个子图显示一次数据划分\n"
    info_text += "• 圆形点: 训练集 (6/7数据)\n"
    info_text += "• 方形点: 测试集 (1/7数据)\n"
    info_text += "• 灰色点: 所有数据参考\n\n"
    info_text += f"总数据点: {len(x_all)}个\n"
    info_text += f"每次训练集: ~{len(folds[0][0])}个点\n"
    info_text += f"每次测试集: ~{len(folds[0][2])}个点"
    
    axes[7].text(0.1, 0.5, info_text, transform=axes[7].transAxes, 
                fontsize=12, verticalalignment='center',
                bbox=dict(boxstyle="round,pad=0.5", fc="lightblue", alpha=0.7))
    
    plt.tight_layout()
    plt.show()

def plot_all_fitted_curves(x_all: np.ndarray, y_all: np.ndarray, all_coeffs: List[np.ndarray]):
    """Plot all 7 fitted curves together."""
    plt.figure(figsize=(12, 8))
    
    # Plot all data points
    plt.scatter(x_all, y_all, alpha=0.7, color='black', s=50, label='所有数据点')
    
    # Generate smooth curve for visualization
    x_smooth = np.linspace(x_all.min() - 1, x_all.max() + 1, 400)
    
    # Colors for different folds
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink']
    
    # Plot each fold's fitted curve
    for i, coeffs in enumerate(all_coeffs):
        y_smooth = poly_evaluate_vectorized(coeffs, x_smooth)
        plt.plot(x_smooth, y_smooth, color=colors[i], linewidth=2.5, 
                label=f'第 {i+1} 折拟合曲线', alpha=0.8)
    
    plt.xlabel('温度 (Temperature)')
    plt.ylabel('冰淇淋销量 (Ice Cream Sales)')
    plt.title('七折交叉验证 - 所有拟合曲线对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

def main():
    """Main training function with k-fold cross validation."""
    # Load data
    x, y = load_data("Ice_cream_selling_data.csv")
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # Split data into 7 folds
    folds = split_data_k_fold(x, y, k=7)
    
    all_coeffs = []
    train_losses = []
    test_losses = []
    
    print("开始七折交叉验证...")
    
    # First, show the data splits
    plot_comparison_all_folds(x, y, folds)
    
    # Perform 7-fold cross validation
    for fold_idx, (x_train, y_train, x_test, y_test, train_indices, test_indices) in enumerate(folds):
        print(f"\n--- 第 {fold_idx + 1} 折 ---")
        print(f"训练集大小: {len(x_train)}, 测试集大小: {len(x_test)}")
        print(f"训练集索引: {train_indices}")
        print(f"测试集索引: {test_indices}")
        
        # Train model
        coeffs = train_model(x_train, y_train, degree=3)
        all_coeffs.append(coeffs)
        
        # Calculate losses
        train_loss = mse_loss(coeffs, x_train, y_train)
        test_loss = mse_loss(coeffs, x_test, y_test)
        
        train_losses.append(train_loss)
        test_losses.append(test_loss)
        
        print(f"训练集损失: {train_loss:.6f}")
        print(f"测试集损失: {test_loss:.6f}")
        print(f"系数: {coeffs}")
        
        # Plot individual fold result with colored points
        plot_fold_result(x, y, x_train, y_train, x_test, y_test, coeffs, fold_idx)
    
    # Print summary statistics
    print("\n=== 交叉验证结果汇总 ===")
    print(f"平均训练损失: {np.mean(train_losses):.6f} (±{np.std(train_losses):.6f})")
    print(f"平均测试损失: {np.mean(test_losses):.6f} (±{np.std(test_losses):.6f})")
    print(f"最小测试损失: {np.min(test_losses):.6f}")
    print(f"最大测试损失: {np.max(test_losses):.6f}")
    
    # Plot all fitted curves together
    plot_all_fitted_curves(x, y, all_coeffs)
    
    # Find the best model (lowest test loss)
    best_idx = np.argmin(test_losses)
    best_coeffs = all_coeffs[best_idx]
    print(f"\n最佳模型: 第 {best_idx + 1} 折")
    print(f"最佳系数: {best_coeffs}")
    print(f"最佳测试损失: {test_losses[best_idx]:.6f}")

if __name__ == "__main__":
    main()