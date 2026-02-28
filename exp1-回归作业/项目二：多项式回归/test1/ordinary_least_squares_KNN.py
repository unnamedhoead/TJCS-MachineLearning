import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import rcParams
import os
import random

# 设置中文字体
rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
rcParams['axes.unicode_minus'] = False    # 正常显示负号

class LeastSquaresRegression:
    """最小二乘法三次多项式回归"""
    
    def __init__(self, degree=3):
        self.degree = degree
        self.coefficients = None
    
    def fit(self, X, y):
        """
        使用最小二乘法拟合多项式曲线
        损失函数: L = Σ(y_i - ŷ_i)² = Σ(y_i - (β₀ + β₁x_i + β₂x_i² + β₃x_i³))²
        通过求解正规方程: β = (XᵀX)⁻¹Xᵀy 得到最优参数
        """
        # 构建设计矩阵
        X_design = np.column_stack([X**i for i in range(self.degree + 1)])
        
        # 求解正规方程
        self.coefficients = np.linalg.inv(X_design.T @ X_design) @ X_design.T @ y
        
        return self
    
    def predict(self, X):
        """预测"""
        X_design = np.column_stack([X**i for i in range(self.degree + 1)])
        return X_design @ self.coefficients
    
    def calculate_loss(self, X, y):
        """计算均方误差损失"""
        y_pred = self.predict(X)
        mse = np.mean((y - y_pred)**2)
        return mse

class KNNRegression:
    """KNN回归（手写实现）"""
    
    def __init__(self, n_neighbors=2):
        self.n_neighbors = n_neighbors
        self.X_train = None
        self.y_train = None
    
    def fit(self, X, y):
        """存储训练数据"""
        self.X_train = X
        self.y_train = y
        return self
    
    def predict(self, X):
        """预测"""
        y_pred = []
        for x in X:
            # 计算距离
            distances = np.abs(self.X_train - x)
            # 获取最近的k个邻居的索引
            nearest_indices = np.argsort(distances)[:self.n_neighbors]
            # 取邻居的平均值作为预测值
            y_pred.append(np.mean(self.y_train[nearest_indices]))
        return np.array(y_pred)
    
    def calculate_loss(self, X, y):
        """计算均方误差损失"""
        y_pred = self.predict(X)
        mse = np.mean((y - y_pred)**2)
        return mse

def split_data_into_folds(temperature, sales, n_folds=7):
    """将数据随机分成n_folds份"""
    # 合并数据以便同时打乱
    data = list(zip(temperature, sales))
    random.shuffle(data)
    
    # 分成n_folds份
    fold_size = len(data) // n_folds
    folds = []
    
    for i in range(n_folds):
        start_idx = i * fold_size
        if i == n_folds - 1:  # 最后一份包含所有剩余数据
            end_idx = len(data)
        else:
            end_idx = (i + 1) * fold_size
        folds.append(data[start_idx:end_idx])
    
    return folds

def main():
    # 读取数据
    csv_file = 'Ice_cream_selling_data.csv'
    
    if not os.path.exists(csv_file):
        print(f"错误：找不到文件 {csv_file}")
        return
    
    try:
        data = pd.read_csv(csv_file)
        temperature = data['Temperature'].values
        sales = data['Ice Cream Sales (units)'].values
    except Exception as e:
        print(f"读取文件时出错: {e}")
        return
    
    # 设置随机种子以确保结果可重现
    random.seed(42)
    
    # 将数据分成7份
    folds = split_data_into_folds(temperature, sales, n_folds=7)
    
    # 存储每次的结果
    all_lsr_predictions = []
    all_knn_predictions = []
    all_lsr_losses = []
    all_knn_losses = []
    
    # 生成预测用的温度范围
    temp_range = np.linspace(temperature.min(), temperature.max(), 300)
    
    # 进行7次交叉验证
    for i in range(7):
        print(f"\n正在进行第 {i+1}/7 次拟合...")
        
        # 准备训练集和测试集
        test_fold = folds[i]
        train_folds = []
        for j in range(7):
            if j != i:
                train_folds.extend(folds[j])
        
        # 分离训练集和测试集
        train_temp, train_sales = zip(*train_folds)
        test_temp, test_sales = zip(*test_fold)
        
        train_temp = np.array(train_temp)
        train_sales = np.array(train_sales)
        test_temp = np.array(test_temp)
        test_sales = np.array(test_sales)
        
        # 创建模型
        lsr = LeastSquaresRegression(degree=3)
        knn = KNNRegression(n_neighbors=2)
        
        # 训练模型
        lsr.fit(train_temp, train_sales)
        knn.fit(train_temp, train_sales)
        
        # 预测
        lsr_predictions = lsr.predict(temp_range)
        knn_predictions = knn.predict(temp_range)
        
        # 计算测试集上的损失
        lsr_test_loss = lsr.calculate_loss(test_temp, test_sales)
        knn_test_loss = knn.calculate_loss(test_temp, test_sales)
        
        # 存储结果
        all_lsr_predictions.append(lsr_predictions)
        all_knn_predictions.append(knn_predictions)
        all_lsr_losses.append(lsr_test_loss)
        all_knn_losses.append(knn_test_loss)
        
        # 显示当前次数的拟合结果
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # 图1: 最小二乘法拟合
        ax1.scatter(train_temp, train_sales, alpha=0.7, label='训练数据点', color='blue')
        ax1.scatter(test_temp, test_sales, alpha=0.7, label='测试数据点', color='red', marker='x')
        ax1.plot(temp_range, lsr_predictions, 'r-', linewidth=2, label='三次多项式拟合曲线')
        ax1.set_xlabel('温度 (°C)')
        ax1.set_ylabel('冰淇淋销量 (单位)')
        ax1.set_title(f'第{i+1}次 - 最小二乘法拟合\n测试集MSE = {lsr_test_loss:.4f}')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # 图2: KNN拟合
        ax2.scatter(train_temp, train_sales, alpha=0.7, label='训练数据点', color='blue')
        ax2.scatter(test_temp, test_sales, alpha=0.7, label='测试数据点', color='red', marker='x')
        ax2.plot(temp_range, knn_predictions, 'g-', linewidth=2, label='KNN拟合曲线 (k=2)')
        ax2.set_xlabel('温度 (°C)')
        ax2.set_ylabel('冰淇淋销量 (单位)')
        ax2.set_title(f'第{i+1}次 - KNN回归拟合\n测试集MSE = {knn_test_loss:.4f}')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.show()
        
        print(f"第{i+1}次完成 - 最小二乘法测试MSE: {lsr_test_loss:.4f}, KNN测试MSE: {knn_test_loss:.4f}")
    
    # 显示所有最小二乘法曲线在一个图中
    plt.figure(figsize=(10, 6))
    colors = ['red', 'blue', 'green', 'orange', 'purple', 'brown', 'pink']
    
    for i in range(7):
        plt.plot(temp_range, all_lsr_predictions[i], 
                color=colors[i], linewidth=2, 
                label=f'第{i+1}次拟合 (MSE={all_lsr_losses[i]:.4f})')
    
    plt.scatter(temperature, sales, alpha=0.7, label='所有数据点', color='black', s=20)
    plt.xlabel('温度 (°C)')
    plt.ylabel('冰淇淋销量 (单位)')
    plt.title('七次最小二乘法拟合曲线对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # 显示所有KNN曲线在一个图中
    plt.figure(figsize=(10, 6))
    
    for i in range(7):
        plt.plot(temp_range, all_knn_predictions[i], 
                color=colors[i], linewidth=2, 
                label=f'第{i+1}次拟合 (MSE={all_knn_losses[i]:.4f})')
    
    plt.scatter(temperature, sales, alpha=0.7, label='所有数据点', color='black', s=20)
    plt.xlabel('温度 (°C)')
    plt.ylabel('冰淇淋销量 (单位)')
    plt.title('七次KNN回归拟合曲线对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    
    # 打印总体统计信息
    print("\n" + "="*50)
    print("七次交叉验证总体结果:")
    print(f"最小二乘法 - 平均测试MSE: {np.mean(all_lsr_losses):.4f} (±{np.std(all_lsr_losses):.4f})")
    print(f"KNN回归 - 平均测试MSE: {np.mean(all_knn_losses):.4f} (±{np.std(all_knn_losses):.4f})")
    print("="*50)

if __name__ == "__main__":
    main()