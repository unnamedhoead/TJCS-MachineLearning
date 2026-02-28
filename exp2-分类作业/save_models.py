"""
保存训练好的KNN和随机森林模型为.pth格式
"""

import argparse
import sys
from pathlib import Path
import pickle
import torch
import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.pipeline import Pipeline

from knn_classifier import load_train_features, load_test_features, run_knn
from random_forest_classifier import run_random_forest


def save_knn_model(
    train_features_path: Path,
    train_images_root: Path,
    test_features_root: Path,
    output_path: Path,
    n_neighbors: int = 10,
    weights: str = "uniform",
    minkowski_p: int = 2,
) -> None:
    """训练KNN模型并保存为.pth文件"""
    print("========== 训练KNN模型 ==========")

    X_train, y_train_names, feature_cols = load_train_features(
        train_features_path, train_images_root
    )
    X_test, y_test_names = load_test_features(test_features_root)

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_names)

    # 创建并训练模型
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)

    knn_model = KNeighborsClassifier(
        n_neighbors=n_neighbors,
        weights=weights,
        p=minkowski_p,
    )
    knn_model.fit(X_train_scaled, y_train)

    # 测试准确率
    X_test_scaled = scaler.transform(X_test)
    y_test = label_encoder.transform(y_test_names)
    from sklearn.metrics import accuracy_score
    accuracy = accuracy_score(y_test, knn_model.predict(X_test_scaled))

    # 保存模型
    model_dict = {
        "model_type": "KNN",
        "model": knn_model,
        "scaler": scaler,
        "label_encoder": label_encoder,
        "feature_cols": feature_cols,
        "n_neighbors": n_neighbors,
        "weights": weights,
        "minkowski_p": minkowski_p,
        "test_accuracy": accuracy,
        "n_features": X_train.shape[1],
    }

    # 使用torch.save保存，内部使用pickle
    torch.save(model_dict, output_path)

    print(f"KNN模型已保存: {output_path}")
    print(f"测试准确率: {accuracy:.4f}")
    print(
        f"模型参数: n_neighbors={n_neighbors}, weights={weights}, p={minkowski_p}")
    print()


def save_random_forest_model(
    train_features_path: Path,
    train_images_root: Path,
    test_features_root: Path,
    output_path: Path,
    n_estimators: int = 300,
    max_depth: int = 5,
    max_features: str = "sqrt",
    criterion: str = "gini",
) -> None:
    """训练随机森林模型并保存为.pth文件"""
    print("========== 训练随机森林模型 ==========")

    X_train, y_train_names, feature_cols = load_train_features(
        train_features_path, train_images_root
    )
    X_test, y_test_names = load_test_features(test_features_root)

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_names)

    # 创建并训练模型
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import accuracy_score

    rf_model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_features=max_features,
        criterion=criterion,
        random_state=42,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    # 测试准确率
    y_test = label_encoder.transform(y_test_names)
    accuracy = accuracy_score(y_test, rf_model.predict(X_test))

    # 保存模型
    model_dict = {
        "model_type": "RandomForest",
        "model": rf_model,
        "label_encoder": label_encoder,
        "feature_cols": feature_cols,
        "n_estimators": n_estimators,
        "max_depth": max_depth,
        "max_features": max_features,
        "criterion": criterion,
        "test_accuracy": accuracy,
        "n_features": X_train.shape[1],
        "feature_importances": rf_model.feature_importances_,
    }

    # 使用torch.save保存，内部使用pickle
    torch.save(model_dict, output_path)

    print(f"随机森林模型已保存: {output_path}")
    print(f"测试准确率: {accuracy:.4f}")
    print(
        f"模型参数: n_estimators={n_estimators}, max_depth={max_depth}, max_features={max_features}")
    print()


def load_knn_model(model_path: Path):
    """加载KNN模型"""
    model_dict = torch.load(model_path, map_location="cpu")
    return model_dict


def load_random_forest_model(model_path: Path):
    """加载随机森林模型"""
    model_dict = torch.load(model_path, map_location="cpu")
    return model_dict


def predict_with_knn(model_path: Path, features: np.ndarray) -> np.ndarray:
    """使用加载的KNN模型进行预测"""
    model_dict = load_knn_model(model_path)
    model = model_dict["model"]
    scaler = model_dict["scaler"]
    label_encoder = model_dict["label_encoder"]

    features_scaled = scaler.transform(features)
    predictions = model.predict(features_scaled)
    class_names = label_encoder.inverse_transform(predictions)

    return class_names


def predict_with_random_forest(model_path: Path, features: np.ndarray) -> np.ndarray:
    """使用加载的随机森林模型进行预测"""
    model_dict = load_random_forest_model(model_path)
    model = model_dict["model"]
    label_encoder = model_dict["label_encoder"]

    predictions = model.predict(features)
    class_names = label_encoder.inverse_transform(predictions)

    return class_names


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="保存训练好的分类模型为.pth格式")

    subparsers = parser.add_subparsers(dest="command", help="选择命令")

    # 保存KNN模型
    knn_parser = subparsers.add_parser("knn", help="保存KNN模型")
    knn_parser.add_argument(
        "--train-features",
        type=Path,
        default=Path("features/train_features_resnet_pca.csv"),
        help="训练特征CSV文件路径",
    )
    knn_parser.add_argument(
        "--train-images",
        type=Path,
        default=Path("train"),
        help="包含按类别划分的训练图像的目录",
    )
    knn_parser.add_argument(
        "--test-features",
        type=Path,
        default=Path("features/test_set"),
        help="测试特征CSV所在的目录",
    )
    knn_parser.add_argument(
        "--output",
        type=Path,
        default=Path("knn_model.pth"),
        help="输出模型路径",
    )
    knn_parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="K近邻中的邻居数量",
    )

    # 保存随机森林模型
    rf_parser = subparsers.add_parser("rf", help="保存随机森林模型")
    rf_parser.add_argument(
        "--train-features",
        type=Path,
        default=Path("features/train_features_resnet_pca.csv"),
        help="训练特征CSV文件路径",
    )
    rf_parser.add_argument(
        "--train-images",
        type=Path,
        default=Path("train"),
        help="包含按类别划分的训练图像的目录",
    )
    rf_parser.add_argument(
        "--test-features",
        type=Path,
        default=Path("features/test_set"),
        help="测试特征CSV所在的目录",
    )
    rf_parser.add_argument(
        "--output",
        type=Path,
        default=Path("random_forest_model.pth"),
        help="输出模型路径",
    )
    rf_parser.add_argument(
        "--n-estimators",
        type=int,
        default=300,
        help="随机森林中的树数量",
    )
    rf_parser.add_argument(
        "--max-depth",
        type=int,
        default=5,
        help="单棵树的最大深度",
    )

    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = parse_args(argv)

    if args.command == "knn":
        save_knn_model(
            train_features_path=args.train_features,
            train_images_root=args.train_images,
            test_features_root=args.test_features,
            output_path=args.output,
            n_neighbors=args.k,
        )
    elif args.command == "rf":
        save_random_forest_model(
            train_features_path=args.train_features,
            train_images_root=args.train_images,
            test_features_root=args.test_features,
            output_path=args.output,
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
        )
    else:
        print("请指定命令: knn 或 rf")
        print("示例: python save_models.py knn --output my_knn.pth")
        print("     python save_models.py rf --output my_rf.pth")


if __name__ == "__main__":
    main(sys.argv[1:])
