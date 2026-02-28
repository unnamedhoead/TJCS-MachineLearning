from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from math import ceil

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

import matplotlib.pyplot as plt

from knn_classifier import (
    configure_matplotlib_font,
    load_test_features,
    load_train_features,
)


def run_random_forest(
    train_features_path: Path,
    train_images_root: Path,
    test_features_root: Path,
    n_estimators: int,
    max_depth: int | None,
    max_features: str,
    min_samples_split: int,
    min_samples_leaf: int,
    class_weight: str | None,
    criterion: str,
    random_state: int,
    n_jobs: int,
    auto_tune: bool,
    cv_folds: int,
    show_plot: bool,
    top_k_features: int,
    log_progress: bool,
    progress_step: int,
    use_oob_score: bool,
) -> None:
    X_train, y_train_names, feature_cols = load_train_features(
        train_features_path, train_images_root
    )
    X_test, y_test_names = load_test_features(test_features_root)

    train_counter = Counter(y_train_names)
    test_counter = Counter(y_test_names)

    print("========== 数据概览 ==========")
    print(f"训练样本数: {len(X_train)}")
    print(f"测试样本数: {len(X_test)}")
    print(f"特征维度: {len(feature_cols)}")
    print(f"随机森林树数量: {n_estimators}")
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
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=n_estimators,
                    max_depth=max_depth,
                    max_features=max_features,
                    min_samples_split=min_samples_split,
                    min_samples_leaf=min_samples_leaf,
                    class_weight=class_weight,
                    criterion=criterion,
                    random_state=random_state,
                    n_jobs=n_jobs,
                    oob_score=use_oob_score,
                ),
            )
        ]
    )

    final_params: dict[str, object]

    if auto_tune:
        if log_progress:
            print("警告: 已启用自动调参，无法同时逐步打印训练进度，log_progress 将被忽略。")
        pipeline.set_params(rf__oob_score=use_oob_score)
        print("开始进行超参数搜索...")
        param_grid = {
            "rf__n_estimators": [100, 200, 400],
            "rf__max_depth": [None, 20, 40],
            "rf__max_features": ["sqrt", "log2"],
            "rf__min_samples_split": [2, 4, 6],
            "rf__min_samples_leaf": [1, 2, 4],
        }
        search = GridSearchCV(
            pipeline,
            param_grid,
            cv=cv_folds,
            scoring="accuracy",
            n_jobs=n_jobs,
        )
        search.fit(X_train, y_train)
        pipeline = search.best_estimator_
        final_params = search.best_params_
        print("超参数搜索完成。")
        print(f"最优参数: {final_params}")
        print(f"交叉验证平均准确率: {search.best_score_:.4f}")
    else:
        rf_model: RandomForestClassifier = pipeline.named_steps["rf"]

        if log_progress:
            print("开始逐步训练随机森林模型并记录进度...")
            rf_model.set_params(warm_start=True)
            rf_model.set_params(oob_score=use_oob_score)

            step = max(1, progress_step)
            total_steps = ceil(n_estimators / step)
            current_estimators = 0

            for step_idx in range(1, total_steps + 1):
                current_estimators = min(
                    current_estimators + step, n_estimators)
                rf_model.set_params(n_estimators=current_estimators)
                rf_model.fit(X_train, y_train)

                train_predictions_step = rf_model.predict(X_train)
                train_accuracy_step = accuracy_score(
                    y_train, train_predictions_step)
                train_error_step = 1.0 - train_accuracy_step
                oob_score_value = getattr(rf_model, "oob_score_", None)

                progress_msg = (
                    f"[Epoch {step_idx}/{total_steps}] 树数量={current_estimators} | "
                    f"训练准确率={train_accuracy_step:.4f} | 训练误差={train_error_step:.4f}"
                )
                if oob_score_value is not None:
                    progress_msg += f" | OOB准确率={oob_score_value:.4f}"

                print(progress_msg)

            print("逐步训练完成。")
        else:
            print("开始训练随机森林模型...")
            rf_model.fit(X_train, y_train)

        final_params = {
            "rf__n_estimators": n_estimators,
            "rf__max_depth": max_depth,
            "rf__max_features": max_features,
            "rf__min_samples_split": min_samples_split,
            "rf__min_samples_leaf": min_samples_leaf,
            "rf__criterion": criterion,
            "rf__class_weight": class_weight,
            "rf__oob_score": use_oob_score,
        }

    final_params.setdefault("rf__oob_score", use_oob_score)

    print("模型训练完成，采用的关键参数:")
    for key, value in final_params.items():
        print(f"  {key}: {value}")

    train_predictions = pipeline.predict(X_train)
    train_accuracy = accuracy_score(y_train, train_predictions)
    print(f"训练集准确率: {train_accuracy:.4f}")

    print("开始在测试集上预测...")
    y_pred = pipeline.predict(X_test)

    accuracy = accuracy_score(y_test, y_pred)
    print(f"随机森林测试集准确率: {accuracy:.4f}")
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

    labels = np.arange(len(target_names))
    cm = confusion_matrix(y_test, y_pred, labels=labels)
    print("混淆矩阵 (标签顺序与上方 target_names 一致):")
    print(cm)

    if show_plot:
        configure_matplotlib_font()
        plot_confusion_matrix(cm, list(target_names), "随机森林 混淆矩阵")
        plt.show()

    rf_model: RandomForestClassifier = pipeline.named_steps["rf"]

    if top_k_features > 0:
        importances = rf_model.feature_importances_
        top_indices = np.argsort(importances)[::-1][:top_k_features]
        print(f"特征重要性前 {top_k_features} 项:")
        for rank, idx in enumerate(top_indices, start=1):
            print(
                f"  Top {rank}: {feature_cols[idx]} (importance={importances[idx]:.4f})"
            )


def plot_confusion_matrix(matrix: np.ndarray, labels: list[str], title: str) -> None:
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
        title=title,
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


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="使用随机森林对图像特征进行分类评估。")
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
        "--n-estimators",
        type=int,
        default=300,
        help="随机森林中的树数量",
    )
    parser.add_argument(
        "--max-depth",
        type=int,
        default=10,
        help="单棵树的最大深度，缺省为不限制",
    )
    parser.add_argument(
        "--max-features",
        choices=["sqrt", "log2", "auto"],
        default="sqrt",
        help="每次分裂时考虑的特征数量",
    )
    parser.add_argument(
        "--min-samples-split",
        type=int,
        default=2,
        help="内部节点再分裂所需的最小样本数",
    )
    parser.add_argument(
        "--min-samples-leaf",
        type=int,
        default=1,
        help="叶节点所需的最小样本数",
    )
    parser.add_argument(
        "--class-weight",
        choices=["balanced", "balanced_subsample", "none"],
        default="balanced",
        help="类别权重设置",
    )
    parser.add_argument(
        "--oob-score",
        action="store_true",
        help="启用袋外(OOB)评估以估计泛化误差",
    )
    parser.add_argument(
        "--criterion",
        choices=["gini", "entropy", "log_loss"],
        default="gini",
        help="节点分裂的评价指标",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子",
    )
    parser.add_argument(
        "--n-jobs",
        type=int,
        default=-1,
        help="并行使用的CPU核数，-1 表示使用全部核",
    )
    parser.add_argument(
        "--auto-tune",
        action="store_true",
        help="通过交叉验证自动搜索超参数",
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
    parser.add_argument(
        "--top-k-features",
        type=int,
        default=10,
        help="打印特征重要性排名的数量，设为0可关闭",
    )
    parser.add_argument(
        "--log-progress",
        action="store_true",
        help="逐步增加树的数量并打印训练过程指标",
    )
    parser.add_argument(
        "--progress-step",
        type=int,
        default=50,
        help="每次增加的树数量，用于记录训练进度",
    )
    return parser.parse_args(argv)


def main(argv: list[str]) -> None:
    args = parse_args(argv)

    class_weight = None if args.class_weight == "none" else args.class_weight

    run_random_forest(
        train_features_path=args.train_features,
        train_images_root=args.train_images,
        test_features_root=args.test_features,
        n_estimators=args.n_estimators,
        max_depth=args.max_depth,
        max_features=args.max_features,
        min_samples_split=args.min_samples_split,
        min_samples_leaf=args.min_samples_leaf,
        class_weight=class_weight,
        criterion=args.criterion,
        random_state=args.seed,
        n_jobs=args.n_jobs,
        auto_tune=args.auto_tune,
        cv_folds=args.cv_folds,
        show_plot=not args.no_plot,
        top_k_features=args.top_k_features,
        log_progress=args.log_progress,
        progress_step=args.progress_step,
        use_oob_score=args.oob_score,
    )


if __name__ == "__main__":
    main(sys.argv[1:])
