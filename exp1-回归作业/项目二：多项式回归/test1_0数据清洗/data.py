#######################
##这个是用来清洗数据的
###########################
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.metrics import mean_squared_error
import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'Arial']
matplotlib.rcParams['axes.unicode_minus'] = False

# 读取原始数据
df = pd.read_csv('rawdata.csv')

# 参数设置
r_distance = 0.2  # 欧式距离阈值
L_threshold = 5   # 偏离阈值
iterations = 100  # 梯度下降迭代次数

# 1. 去除极为相似的数据点（欧式距离小于r）
def remove_similar_points(df, r):
    to_remove = []
    for i in range(len(df)):
        if i in to_remove:
            continue
        for j in range(i+1, len(df)):
            if j in to_remove:
                continue
            dist = np.sqrt((df.iloc[i]['x'] - df.iloc[j]['x'])**2 + 
                          (df.iloc[i]['y'] - df.iloc[j]['y'])**2)
            if dist < r:
                to_remove.append(j)
    
    # 去除重复的索引并排序
    to_remove = sorted(list(set(to_remove)))
    
    # 保留未标记为删除的点
    filtered_df = df.drop(to_remove).reset_index(drop=True)
    return filtered_df

# 2. 使用多项式回归拟合曲线
def fit_polynomial(df, degree=3, iterations=100):
    X = df['x'].values.reshape(-1, 1)
    y = df['y'].values
    
    # 使用多项式特征
    poly = PolynomialFeatures(degree=degree)
    X_poly = poly.fit_transform(X)
    
    # 使用线性回归（相当于梯度下降的解析解）
    model = LinearRegression()
    model.fit(X_poly, y)
    
    return model, poly

# 3. 去除偏离拟合曲线的极端数据点
def remove_outliers(df, model, poly, L):
    X = df['x'].values.reshape(-1, 1)
    y = df['y'].values
    
    # 计算预测值
    X_poly = poly.transform(X)
    y_pred = model.predict(X_poly)
    
    # 计算垂直距离
    vertical_distances = np.abs(y - y_pred)
    
    # 标记需要保留的点
    keep_indices = vertical_distances <= L
    
    # 保留未偏离的点
    filtered_df = df[keep_indices].reset_index(drop=True)
    return filtered_df

# 执行数据处理流程
print("原始数据点数量:", len(df))

# 第一步：去除相似点
df_step1 = remove_similar_points(df, r_distance)
print("去除相似点后数量:", len(df_step1))

# 第二步：拟合曲线并去除偏离点
model, poly = fit_polynomial(df_step1, degree=3, iterations=iterations)
df_final = remove_outliers(df_step1, model, poly, L_threshold)
print("去除偏离点后数量:", len(df_final))

# 保存处理后的数据
df_final.to_csv('data.csv', index=False)
print("处理后的数据已保存到 data.csv")

# 可视化对比
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))

# 左图：原始数据
ax1.scatter(df['x'], df['y'], color='blue', alpha=0.7, label='原始数据点')
ax1.set_title('数据处理前')
ax1.set_xlabel('x')
ax1.set_ylabel('y')
ax1.grid(True, alpha=0.3)
ax1.legend()

# 右图：处理后的数据
ax2.scatter(df_final['x'], df_final['y'], color='red', alpha=0.7, label='处理后数据点')

# 绘制拟合曲线
x_plot = np.linspace(df_final['x'].min(), df_final['x'].max(), 100).reshape(-1, 1)
x_plot_poly = poly.transform(x_plot)
y_plot = model.predict(x_plot_poly)
ax2.plot(x_plot, y_plot, 'g-', linewidth=2, label='拟合曲线')

ax2.set_title('数据处理后')
ax2.set_xlabel('x')
ax2.set_ylabel('y')
ax2.grid(True, alpha=0.3)
ax2.legend()

plt.tight_layout()
plt.show()

# 打印拟合曲线参数
coef = model.coef_
intercept = model.intercept_
print(f"\n拟合曲线参数:")
print(f"f(x) = {coef[3]:.4f}x³ + {coef[2]:.4f}x² + {coef[1]:.4f}x + {intercept:.4f}")