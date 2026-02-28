项目结构说明
====================

本项目用于基于图像特征的多分类任务，支持KNN与随机森林等方法。

目录结构
--------------------

├── final_model.pth                  # 训练好的深度学习模型权重（可选）
├── image_features_244d.csv          # 原始特征文件（可选）
├── knn_classifier.py                # KNN分类器主程序
├── model.py                         # 深度学习模型定义（可选）
├── run.py                           # 深度学习模型推理脚本（可选）
├── random_forest_classifier.py      # 随机森林分类器主程序
├── train_features_resnet_pca.csv    # 训练集特征（主用）
├── features/
│   ├── train_features_resnet_pca.csv    # 训练集特征（同上）
│   └── test_set/
│       ├── butterfly_features.csv       # 各类别测试集特征
│       ├── cat_features.csv
│       └── ...
├── train/                          # 训练图片，按类别分文件夹
│   ├── butterfly/
│   ├── cat/
│   └── ...
├── test/                           # 测试图片，按类别分文件夹
│   ├── butterfly/
│   ├── cat/
│   └── ...
├── 32乘32的图片/                   # 备用图片数据（可选）
│   ├── train/
│   └── test/
└── __pycache__/                    # Python缓存文件夹

主要文件说明
--------------------
- knn_classifier.py                KNN分类、特征加载、评估与可视化
- random_forest_classifier.py      随机森林分类、特征加载、评估与可视化，支持训练过程日志
- model.py, run.py                 深度学习模型定义与推理（如有）
- features/train_features_resnet_pca.csv   训练集特征（CSV，含image_name与feature_*列）
- features/test_set/*.csv          测试集特征（每类一个CSV，含feature_*列）
- train/, test/                    原始图片，按类别分文件夹

运行方法
--------------------
KNN分类：
    python knn_classifier.py --train-images train --test-features features/test_set

随机森林分类（含训练过程日志）：
    python random_forest_classifier.py --train-images train --test-features features/test_set --log-progress --progress-step 25 --oob-score

参数说明请用 --help 查看。

