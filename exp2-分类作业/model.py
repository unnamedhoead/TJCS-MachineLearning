import torch
import torch.nn as nn
import pandas as pd
from sklearn.preprocessing import  LabelEncoder
import numpy as np

class AdvancedFeatureClassifier(nn.Module):
    """更先进的分类器，包含残差连接"""
    
    def __init__(self, input_dim=244, hidden_dims=[512, 256, 128], num_classes=10, dropout_rate=0.3):
        super(AdvancedFeatureClassifier, self).__init__()
        
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, hidden_dims[0]),
            nn.BatchNorm1d(hidden_dims[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate)
        )
        
        # 残差块
        self.residual_blocks = nn.ModuleList()
        for i in range(len(hidden_dims) - 1):
            block = nn.Sequential(
                nn.Linear(hidden_dims[i], hidden_dims[i+1]),
                nn.BatchNorm1d(hidden_dims[i+1]),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_dims[i+1], hidden_dims[i+1]),
                nn.BatchNorm1d(hidden_dims[i+1]),
                nn.ReLU(inplace=True),
            )
            self.residual_blocks.append(block)
            
        self.output_layer = nn.Linear(hidden_dims[-1], num_classes)
        
    def forward(self, x):
        x = self.input_layer(x)
        
        for block in self.residual_blocks:
            residual = x
            # 如果维度不匹配，使用线性变换调整残差连接
            if x.shape[1] != block[0].out_features:
                residual = nn.Linear(x.shape[1], block[0].out_features).to(x.device)(x)
            x = block(x) + residual
            x = torch.relu(x)
            
        return self.output_layer(x)
    
# 加载您自己的数据的示例函数
def load_your_own_data(csv_file_path,inputdim,labels_en = True):
    """
    从CSV文件加载244维特征数据
    假设CSV格式: 每行是一个样本，前244列是特征，最后一列是标签
    """
    data = pd.read_csv(csv_file_path)
    
    # 分离特征和标签
    features = data.iloc[1:, :inputdim].values.astype(np.float32)
    if labels_en:
        labels = data.iloc[1:, inputdim+1].values
    
    # 如果标签是字符串，编码为数字
    if labels_en and isinstance(labels[0], str):
        label_encoder = LabelEncoder()
        labels = label_encoder.fit_transform(labels)

    if labels_en:
        return features, labels
    else:    
        return features

# 在主函数中使用您自己的数据：
# features, labels = load_your_own_data("your_data.csv")
