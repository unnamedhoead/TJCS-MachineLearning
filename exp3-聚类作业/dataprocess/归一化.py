"""
data_normalization.py
用于对信用卡客户数据进行标准化/归一化处理
"""

import pandas as pd
import numpy as np
import os
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """加载数据并进行初步处理"""
    # 获取当前文件的目录
    current_dir = os.path.dirname(os.path.abspath(__file__))
    # 构建数据文件的路径
    data_path = os.path.join(current_dir, '..', 'data', 'rawdata.csv')
    
    # 读取数据
    print("正在加载数据...")
    df = pd.read_csv(data_path)
    print(f"原始数据形状: {df.shape}")
    print(f"原始数据列名: {list(df.columns)}")
    
    return df

def handle_missing_values(df):
    """处理缺失值"""
    print("\n检查缺失值...")
    print(df.isnull().sum())
    
    # 如果有缺失值，可以选择填充或删除
    # 这里我们使用中位数填充数值列的缺失值
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    
    for col in numeric_cols:
        if df[col].isnull().any():
            median_val = df[col].median()
            df[col] = df[col].fillna(median_val)
            print(f"列 '{col}' 的缺失值已用中位数 {median_val:.2f} 填充")
    
    return df

def normalize_data(df, method='standard'):
    """
    对数据进行归一化/标准化处理
    
    参数:
    df: 原始数据框
    method: 标准化方法，可选 'standard'(标准化) 或 'minmax'(归一化)
    """
    # 排除CUST_ID列，因为这是标识列不需要处理
    features_to_normalize = df.columns.drop('CUST_ID')
    
    print(f"\n将对以下 {len(features_to_normalize)} 个特征进行{method}处理:")
    print(list(features_to_normalize))
    
    # 创建标准化器
    if method == 'standard':
        scaler = StandardScaler()
        method_name = "标准化(StandardScaler)"
    elif method == 'minmax':
        scaler = MinMaxScaler()
        method_name = "归一化(MinMaxScaler)"
    else:
        raise ValueError("方法必须是 'standard' 或 'minmax'")
    
    # 对特征进行标准化
    df_normalized = df.copy()
    normalized_features = scaler.fit_transform(df[features_to_normalize])
    
    # 将标准化后的数据放回数据框
    df_normalized[features_to_normalize] = normalized_features
    
    print(f"\n{method_name}完成!")
    
    # 显示标准化前后的统计信息对比
    print("\n标准化前后统计信息对比:")
    print("="*60)
    
    # 随机选择几个特征展示对比
    sample_features = features_to_normalize[:3]  # 显示前3个特征
    
    for feature in sample_features:
        print(f"\n特征: {feature}")
        print(f"标准化前 - 均值: {df[feature].mean():.4f}, 标准差: {df[feature].std():.4f}")
        print(f"标准化后 - 均值: {df_normalized[feature].mean():.4f}, 标准差: {df_normalized[feature].std():.4f}")
    
    return df_normalized, scaler

def save_processed_data(df_normalized, scaler=None):
    """保存处理后的数据"""
    # 构建保存路径
    current_dir = os.path.dirname(os.path.abspath(__file__))
    save_path = os.path.join(current_dir, '..', 'data', 'data1.csv')
    
    # 保存数据
    df_normalized.to_csv(save_path, index=False)
    print(f"\n处理后的数据已保存到: {save_path}")
    print(f"保存的数据形状: {df_normalized.shape}")
    
    # 如果提供了scaler，也保存它（可选）
    if scaler is not None:
        scaler_path = os.path.join(current_dir, '..', 'data', 'scaler_info.txt')
        with open(scaler_path, 'w') as f:
            f.write(f"标准化器类型: {type(scaler).__name__}\n")
            f.write(f"均值: {scaler.mean_}\n" if hasattr(scaler, 'mean_') else "")
            f.write(f"标准差: {scaler.scale_}\n" if hasattr(scaler, 'scale_') else "")
            f.write(f"数据范围: {scaler.data_range_}\n" if hasattr(scaler, 'data_range_') else "")
            f.write(f"最小值: {scaler.data_min_}\n" if hasattr(scaler, 'data_min_') else "")
        print(f"标准化器信息已保存到: {scaler_path}")

def main():
    """主函数"""
    print("="*60)
    print("信用卡客户数据标准化处理程序")
    print("="*60)
    
    try:
        # 1. 加载数据
        df = load_and_prepare_data()
        
        # 2. 处理缺失值
        df = handle_missing_values(df)
        
        # 3. 标准化数据（这里使用标准化，您也可以改为'minmax'使用归一化）
        print("\n" + "="*60)
        print("开始标准化处理...")
        df_normalized, scaler = normalize_data(df, method='standard')
        
        # 4. 保存处理后的数据
        save_processed_data(df_normalized, scaler)
        
        # 5. 显示处理后的数据预览
        print("\n" + "="*60)
        print("处理后的数据预览（前5行）:")
        print(df_normalized.head())
        
        print("\n" + "="*60)
        print("数据处理完成！")
        
    except FileNotFoundError:
        print("错误: 找不到 rawdata.csv 文件")
        print("请确保 rawdata.csv 文件在 ../data/ 目录下")
    except Exception as e:
        print(f"处理过程中发生错误: {str(e)}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()