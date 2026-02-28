import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
import pandas as pd
from sklearn.model_selection import train_test_split
import random

features = 2  # 影响因子数量
learnrate = 1e-2  # 学习率
iterations = 1000  # 迭代次数
regularization = 0  # 正则化系数

mpl.rcParams["font.sans-serif"] = ["SimHei"]  # 设置显示中文字体 宋体
mpl.rcParams["axes.unicode_minus"] = False


def clear_nan(df):
    """去除缺失值并重置索引"""
    df = df.dropna()
    df = df.reset_index(drop=True)
    print("缺失值处理后数据预览：")
    print(df.head())
    return df


def preprocess_data(X, y):
    """标准化特征和目标变量"""
    X_means = X.mean()
    X_stds = X.std()
    y_mean = y.mean()
    y_std = y.std()
    X_norm = (X - X_means) / X_stds
    y_norm = (y - y_mean) / y_std
    count = 0
    index = 0 
    for elem in X_norm.values:
        for i in elem:
            if(i >=3 or i <= -3):
                X_norm.drop( index ,inplace=True,axis= 0)
                y_norm.drop(index ,inplace=True,axis= 0)
                count += 1
                break
        index += 1
    
    X_norm.reset_index()
    y_norm.reset_index()
    index =0

    for i in y_norm:
        if(i >=3 or i <= -3):
                X_norm.drop( index ,inplace=True,axis= 0)
                y_norm.drop(index ,inplace=True,axis= 0)
                count += 1
                break
        index +=1

    if(count != 0):
        print(f"去除了 {count}行数据，这些数据的偏差过大")

    return X_norm, y_norm, X_means, X_stds, y_mean, y_std


def mean_squared_error(primitive, prediction):
    return np.mean((prediction - primitive) ** 2) / 2


def r2_score(primitive, prediction):
    true_avg = np.mean(primitive)
    return 1 - np.sum((prediction - primitive) ** 2) / np.sum((primitive - true_avg) ** 2)

def L1_regularization(X):
    L1_x= []
    for i in X:
        if i > 0:
            L1_x.append(1)
        elif i < 0:
            L1_x.append(-1)
        else:
            L1_x.append(random.random()*2 -1)
    return regularization * np.array(L1_x)


class MultivariableLinearRegression:
    def __init__(self):
        self.weights = None
        self.bias = None
        self.cost_history = []

    def fit(self, X, y, learning_rate=0.01, n_iterations=1000):
        n_samples, n_features = X.shape

        # 初始化
        self.weights = np.zeros(n_features)
        self.bias = 0
        self.cost_history = []

        # 梯度下降
        for i in range(n_iterations):
            # 前向传播
            y_predicted = self.predict(X)

            # 梯度计算
            dw = (1/n_samples) * ( np.dot(X.T, (y_predicted - y)) + L1_regularization(self.weights))
            db = (1/n_samples) * np.sum(y_predicted - y)

            # 更新
            self.weights -= learning_rate * dw
            self.bias -= learning_rate * db

            # 计算损失值 (MSE)
            cost = np.mean((y_predicted - y) ** 2)
            self.cost_history.append(cost)

            if i % 100 == 0:
                print(f"Iteration {i:>5}: Cost = {cost:.4f}")

    def predict(self, X):
        return np.dot(X, self.weights) + self.bias

    def score(self, X, y):
        y_pred = self.predict(X)
        return r2_score(y, y_pred)

    def mean_squared_error(self, X, y):
        y_pred = self.predict(X)
        return mean_squared_error(y, y_pred)
    
    def process_weights(self,x_mean,x_std,y_mean,y_std):
        self.weights = np.divide(self.weights,x_std)
        self.weights *= y_std
        self.bias *= y_std
        self.bias = self.bias + y_mean - np.dot(x_mean , self.weights)

def plot_results(y, y_pred, cost_history):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot actual vs predicted
    axes[0].scatter(y, y_pred, alpha=0.6)
    axes[0].plot([y.min(), y.max()], [y.min(), y.max()], 'r--', lw=2)
    axes[0].set_xlabel('真实值')
    axes[0].set_ylabel('预测值')
    axes[0].set_title('预测值偏差')
    axes[0].grid(True)

    # Plot cost history
    axes[1].plot(cost_history)
    axes[1].set_xlabel('迭代次数')
    axes[1].set_ylabel('MSE损失函数')
    axes[1].set_title('迭代图像')
    axes[1].grid(True)

    plt.tight_layout()
    plt.show()


def main():
    print("Multivariable Linear Regression")
    print("=" * 40)

    original_file = pd.read_csv('train.csv')

    columns_to_select_X = ['CRIM', 'ZN', 'INDUS', 'CHAS', 'NOX',
                           'RM', 'AGE', 'DIS', 'RAD', 'TAX', 'PTRATIO', 'B', 'LSTAT']

    # 数据清洗
    original_file = clear_nan(original_file)
    X_raw = original_file[columns_to_select_X]
    y_raw = original_file['MEDV']

    # 数据标准化
    X_norm, y_norm, X_means, X_stds, y_mean, y_std = preprocess_data(
        X_raw, y_raw)

    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        X_norm, y_norm, test_size=0.2, random_state=42)
    print(f"Training set: {X_train.shape[0]} 条")
    print(f"Test set: {X_test.shape[0]} 条")

    # 训练模型
    print("\nTraining model...")
    model = MultivariableLinearRegression()
    model.fit(X_train.values, y_train.values, learning_rate=learnrate,
              n_iterations=iterations)

    # 反标准化用于可视化和评估
    model.process_weights(X_means, X_stds, y_mean, y_std)
    X_train = X_train * X_stds + X_means
    X_test  = X_test * X_stds + X_means
    y_train = y_train * y_std + y_mean
    y_test  = y_test * y_std +y_mean

    y_pred_test_real = model.predict(X_test)

    # 评估模型
    print("\n模型评估:")
    print(f"Training MSE: {model.mean_squared_error(X_train.values, y_train.values):.4f}")
    print(f"Test MSE: {mean_squared_error(y_pred_test_real, y_test):.4f}")
    print(f"Training R²: {model.score(X_train.values, y_train.values):.4f}")
    print(f"Test R²: {r2_score(y_pred_test_real, y_test):.4f}")

    print(f"\nLearned weights: ")
    print(model.weights)
    print(f"Learned bias: {model.bias:.4f}")

    # 可视化
    plot_results(y_test, y_pred_test_real, model.cost_history)


if __name__ == "__main__":
    main()
