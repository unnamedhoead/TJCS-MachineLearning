from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

import matplotlib.pyplot as plt
from matplotlib import font_manager


def build_image_class_map(image_root: Path) -> dict[str, str]:
    """Map each image filename to its class name based on the folder structure."""
    mapping: dict[str, str] = {}
    for class_dir in image_root.iterdir():
        if not class_dir.is_dir():
            continue
        class_name = class_dir.name
        for image_path in class_dir.iterdir():
            if image_path.is_file():
                mapping[image_path.name] = class_name
    return mapping


def load_train_features(train_features_path: Path, train_images_root: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    train_df = pd.read_csv(train_features_path)

    if "image_name" not in train_df.columns:
        raise ValueError("训练特征文件缺少 image_name 列，无法对齐标签。")

    feature_cols = [
        col for col in train_df.columns if col.startswith("feature_")]
    if not feature_cols:
        raise ValueError("训练特征文件中找不到 feature_* 列。")

    image_to_class = build_image_class_map(train_images_root)

    train_df["class_name"] = train_df["image_name"].map(image_to_class)
    if train_df["class_name"].isna().any():
        missing = train_df.loc[train_df["class_name"].isna(),
                               "image_name"].unique()
        raise ValueError(
            "以下图片在训练目录中找不到，请检查数据一致性: " + ", ".join(missing)
        )

    features = train_df[feature_cols].values.astype(np.float32)
    class_names = train_df["class_name"].values
    return features, class_names, feature_cols


def load_test_features(test_features_root: Path) -> tuple[np.ndarray, np.ndarray]:
    all_features = []
    all_labels = []

    for csv_path in sorted(test_features_root.glob("*_features.csv")):
        class_name = csv_path.stem.replace("_features", "")
        df = pd.read_csv(csv_path)
        feature_cols = [
            col for col in df.columns if col.startswith("feature_")]
        if not feature_cols:
            raise ValueError(f"文件 {csv_path.name} 中缺少 feature_* 列。")
        features = df[feature_cols].values.astype(np.float32)
        labels = np.full(features.shape[0], class_name, dtype=object)

        all_features.append(features)
        all_labels.append(labels)

    if not all_features:
        raise ValueError("未在测试特征目录中找到 *_features.csv 文件。")

    return np.vstack(all_features), np.concatenate(all_labels)


def run_knn(
    train_features_path: Path,
    train_images_root: Path,
    test_features_root: Path,
    n_neighbors: int,
    show_plot: bool,
    weights: str,
    minkowski_p: int,
    auto_tune: bool,
    cv_folds: int,
) -> None:
    X_train, y_train_names, feature_cols = load_train_features(
        train_features_path, train_images_root)
    X_test, y_test_names = load_test_features(test_features_root)

    train_counter = Counter(y_train_names)
    test_counter = Counter(y_test_names)

    print("========== 数据概览 ==========")
    print(f"训练样本数: {len(X_train)}")
    print(f"测试样本数: {len(X_test)}")
    print(f"特征维度: {len(feature_cols)}")
    print(f"K 值: {n_neighbors}")
    print("训练集类别分布:")
    for label, count in sorted(train_counter.items()):
        print(f"  {label}: {count}")
    print("测试集类别分布:")
    for label, count in sorted(test_counter.items()):
        print(f"  {label}: {count}")
    print("==============================")

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError(
            "训练集与测试集特征维度不一致: "
            f"train={X_train.shape[1]}, test={X_test.shape[1]}"
        )

    label_encoder = LabelEncoder()
    y_train = label_encoder.fit_transform(y_train_names)

    unknown_classes = sorted(set(y_test_names) - set(label_encoder.classes_))
    if unknown_classes:
        raise ValueError(
            "测试集包含训练集中未出现的类别: " + ", ".join(unknown_classes)
        )

    y_test = label_encoder.transform(y_test_names)

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "knn",
                KNeighborsClassifier(
                    n_neighbors=n_neighbors,
                    weights=weights,
                    p=minkowski_p,
                ),
            ),
        ]
    )

    final_params: dict[str, object]

    if auto_tune:
        print("开始进行超参数搜索...")
        param_grid = {
            "knn__n_neighbors": [3, 5, 7, 9, 11, 13],
            "knn__weights": ["uniform", "distance"],
            "knn__p": [1, 2],
        }
        search = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv_folds,
            scoring="accuracy",
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        pipeline = search.best_estimator_
        final_params = search.best_params_
        print("超参数搜索完成。")
        print(f"最优参数: {final_params}")
        print(f"交叉验证平均准确率: {search.best_score_:.4f}")
    else:
        print("开始训练KNN模型...")
        pipeline.fit(X_train, y_train)
        final_params = {
            "knn__n_neighbors": n_neighbors,
            "knn__weights": weights,
            "knn__p": minkowski_p,
        }

    print(
        "使用参数训练完成: "
        f"n_neighbors={final_params['knn__n_neighbors']}, "
        f"weights={final_params['knn__weights']}, "
        f"p={final_params['knn__p']}"
    )

    train_accuracy = accuracy_score(y_train, pipeline.predict(X_train))
    print(f"训练集准确率: {train_accuracy:.4f}")

    print("开始在测试集上预测...")
    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"K = {n_neighbors} 时的测试集准确率: {accuracy:.4f}")
    print()

    target_names = label_encoder.classes_
    print("分类报告:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=target_names,
            zero_division=0,
        )
    )

    labels = np.arange(len(label_encoder.classes_))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("混淆矩阵 (标签顺序与上方 target_names 一致):")
    print(cm)

    if show_plot:
        configure_matplotlib_font()
        plot_confusion_matrix(cm, list(target_names))
        plt.show()


def plot_confusion_matrix(matrix: np.ndarray, labels: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        ylabel="真实标签",
        xlabel="预测标签",
        title="KNN 混淆矩阵",
    )

    plt.setp(ax.get_xticklabels(), rotation=45,
             ha="right", rotation_mode="anchor")

    max_value = matrix.max() if matrix.size else 0
    threshold = max_value / 2.0 if max_value else 0
    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            ax.text(
                j,
                i,
                f"{int(matrix[i, j])}",
                ha="center",
                va="center",
                color="white" if matrix[i, j] > threshold else "black",
            )

    fig.tight_layout()


def configure_matplotlib_font() -> None:
    # Choose the first available font from the candidate list to display Chinese characters.
    candidates = [
        "SimHei",
        "Microsoft YaHei",
        "Microsoft JhengHei",
        "KaiTi",
        "STHeiti",
        "Arial Unicode MS",
    ]
    available = {font.name for font in font_manager.fontManager.ttflist}
    for font_name in candidates:
        if font_name in available:
            plt.rcParams["font.sans-serif"] = [font_name]
            break
    else:
        print("警告: 未找到支持中文的字体，图像中的中文可能无法正常显示。")

    plt.rcParams["axes.unicode_minus"] = False


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用K近邻对图像特征进行分类评估。")
    parser.add_argument(
        "--train-features",
        type=Path,
        default=Path("features/train_features_resnet_pca.csv"),
        help="训练特征CSV文件路径",
    )
    parser.add_argument(
        "--train-images",
        type=Path,
        default=Path("train"),
        help="包含按类别划分的训练图像的目录，用于获取标签",
    )
    parser.add_argument(
        "--test-features",
        type=Path,
        default=Path("features/test_set"),
        help="测试特征CSV所在的目录，每个类别一个文件",
    )
    parser.add_argument(
        "--k",
        type=int,
        default=10,
        help="K近邻中的邻居数量",
    )
    parser.add_argument(
        "--weights",
        choices=["uniform", "distance"],
        default="uniform",
        help="K近邻的权重方式",
    )
    parser.add_argument(
        "--p",
        type=int,
        default=2,
        help="闵可夫斯基距离的 p 参数 (1 为曼哈顿距离, 2 为欧氏距离)",
    )
    parser.add_argument(
        "--auto-tune",
        action="store_true",
        help="通过交叉验证自动搜索更优的 KNN 超参数",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="超参数搜索时使用的交叉验证折数",
    )
    parser.add_argument(
        "--no-plot",
        action="store_true",
        help="关闭混淆矩阵可视化显示",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = parse_args(argv)

    run_knn(
        train_features_path=args.train_features,
        train_images_root=args.train_images,
        test_features_root=args.test_features,
        n_neighbors=args.k,
        show_plot=not args.no_plot,
        weights=args.weights,
        minkowski_p=args.p,
        auto_tune=args.auto_tune,
        cv_folds=args.cv_folds,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
