from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import seaborn as sns
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')


sns.set_style('whitegrid')


def load_data(path='data2.csv'):
    print(f"读取数据: {path}")
    df = pd.read_csv(path)
    return df


def run_kmeans_experiments(X, k_range=range(2, 13), random_state=42):
    results = []
    for k in k_range:
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(X)
        sil = silhouette_score(X, labels)
        cal = calinski_harabasz_score(X, labels)
        dav = davies_bouldin_score(X, labels)
        inertia = km.inertia_
        results.append({'k': k, 'silhouette': sil, 'calinski': cal,
                        'davies_bouldin': dav, 'inertia': inertia, 'model': km, 'labels': labels})
        print(
            f"K={k}: Silhouette={sil:.4f}, Calinski={cal:.1f}, Davies={dav:.4f}, Inertia={inertia:.1f}")
    return results


def choose_best_by_silhouette(results):
    best = max(results, key=lambda r: r['silhouette'])
    return best


def save_kmeans_outputs(df, X, best, out_prefix='kmeans'):
    k = best['k']
    labels = best['labels']
    model = best['model']

    df_out = df.copy()
    df_out['Cluster'] = labels

    # 计算与质心的距离作为置信度近似
    centers = model.cluster_centers_
    dists = np.linalg.norm(X - centers[labels], axis=1)
    # 归一化为 0-1，1 表示更接近质心
    conf = 1 - (dists - dists.min()) / (dists.max() - dists.min() + 1e-9)
    df_out['Cluster_Distance'] = dists
    df_out['Cluster_Confidence'] = conf

    csv_name = f"{out_prefix}_clustering_results.csv"
    df_out.to_csv(csv_name, index=False)
    print(f"KMeans 结果已保存: {csv_name}")
    return df_out


def plot_selection_metrics(results, out_file='kmeans_cluster_selection.png'):
    ks = [r['k'] for r in results]
    sil = [r['silhouette'] for r in results]
    cal = [r['calinski'] for r in results]
    dav = [r['davies_bouldin'] for r in results]
    inertia = [r['inertia'] for r in results]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    axes[0, 0].plot(ks, sil, 'o-')
    axes[0, 0].set_title('Silhouette Score (higher better)')

    axes[0, 1].plot(ks, cal, 's-', color='green')
    axes[0, 1].set_title('Calinski-Harabasz (higher better)')

    axes[1, 0].plot(ks, dav, '^-', color='orange')
    axes[1, 0].set_title('Davies-Bouldin (lower better)')

    axes[1, 1].plot(ks, inertia, 'D-', color='purple')
    axes[1, 1].set_title('Inertia (elbow)')

    for ax in axes.flatten():
        ax.set_xlabel('n_clusters')
        ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"聚类选择图已保存: {out_file}")


def plot_cluster_overview(df_out, k, out_file='kmeans_cluster_overview.png'):
    counts = df_out['Cluster'].value_counts().sort_index()
    colors = plt.cm.Set3(np.linspace(0, 1, k))

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    bars = axes[0].bar(range(k), counts.values,
                       color=colors, edgecolor='black')
    axes[0].set_xlabel('Cluster')
    axes[0].set_ylabel('Number of samples')
    axes[0].set_title('Cluster Size Distribution')
    axes[0].set_xticks(range(k))

    for bar, c in zip(bars, counts.values):
        axes[0].text(bar.get_x() + bar.get_width()/2., c + 2, f'{c}\n({c/len(df_out)*100:.1f}%)',
                     ha='center', va='bottom', fontsize=9)

    axes[1].hist(df_out['Cluster_Confidence'],
                 bins=30, edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Cluster Confidence')
    axes[1].set_ylabel('Frequency')
    axes[1].set_title('Assignment Confidence Distribution')

    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"聚类概览图已保存: {out_file}")


def plot_feature_distributions(df_out, feature_names, k, out_file='kmeans_feature_distributions.png'):
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    for idx, (feature, ax) in enumerate(zip(feature_names, axes.flatten())):
        data_for_plot = [df_out[df_out['Cluster'] == c]
                         [feature].values for c in sorted(df_out['Cluster'].unique())]
        parts = ax.violinplot(data_for_plot, showmeans=True, showmedians=True)
        for pc in parts['bodies']:
            pc.set_facecolor('#D43F3A')
            pc.set_edgecolor('black')
            pc.set_alpha(0.7)
        ax.set_title(feature)
        ax.set_xticks(range(1, k+1))
        ax.set_xticklabels([f'Cluster {i}' for i in range(k)])
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"特征分布图已保存: {out_file}")


def plot_tsne(df_out, X_scaled, labels, k, out_file='kmeans_tsne_visualization.png'):
    try:
        from sklearn.manifold import TSNE
        X2 = TSNE(n_components=2, random_state=42,
                  perplexity=30).fit_transform(X_scaled)
        method = 't-SNE'
    except Exception:
        from sklearn.decomposition import PCA
        X2 = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
        method = 'PCA'

    plt.figure(figsize=(12, 9))
    scatter = plt.scatter(X2[:, 0], X2[:, 1], c=labels, cmap='tab20',
                          s=20, alpha=0.7, edgecolors='w', linewidth=0.4)

    plt.scatter(centroids[:, 0], centroids[:, 1], c='red',
                marker='x', s=100, label='Centroids')

    plt.title(f'{method} Visualization of KMeans Clusters (k={k})')
    plt.xlabel('Dim 1')
    plt.ylabel('Dim 2')
    plt.legend(*scatter.legend_elements(), title='Clusters',
               loc='upper right', bbox_to_anchor=(1.15, 1))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"二维投影图已保存: {out_file}")


def compare_with_existing(df, X_scaled, kmeans_best, out_file='combined_metrics.png'):
    # 尝试加载 gmm_clustering_results.csv 和 DBSCAN 结果以进行对比
    metrics = []
    # 添加 KMeans 指标
    km_labels = kmeans_best['labels']
    metrics.append({'method': 'KMeans',
                    'silhouette': silhouette_score(X_scaled, km_labels),
                    'calinski': calinski_harabasz_score(X_scaled, km_labels),
                    'davies': davies_bouldin_score(X_scaled, km_labels)})

    if os.path.exists('gmm_clustering_results.csv'):
        gmm = pd.read_csv('gmm_clustering_results.csv')
        if 'Cluster' in gmm.columns:
            labels = gmm['Cluster'].values
            metrics.append({'method': 'GMM',
                            'silhouette': silhouette_score(X_scaled, labels),
                            'calinski': calinski_harabasz_score(X_scaled, labels),
                            'davies': davies_bouldin_score(X_scaled, labels)})
            print('已加载 gmm_clustering_results.csv 进行比较')

    # 搜索可能的 DBSCAN 输出
    dbscan_path = None
    if os.path.exists(os.path.join('manbaout1', 'DBSCN', 'clustering_results_adjusted.csv')):
        dbscan_path = os.path.join(
            'manbaout1', 'DBSCN', 'clustering_results_adjusted.csv')
    if dbscan_path and os.path.exists(dbscan_path):
        db = pd.read_csv(dbscan_path)
        # 尝试找 label 列名
        label_col = None
        for cand in ['Cluster', 'cluster', 'label', 'labels']:
            if cand in db.columns:
                label_col = cand
                break
        if label_col is not None:
            labels = db[label_col].values
            # 可能 DBSCAN 使用 -1 标记噪声，剔除噪声样本用于部分指标
            valid_idx = labels != -1
            if valid_idx.sum() > 10:
                metrics.append({'method': 'DBSCAN',
                                'silhouette': silhouette_score(X_scaled[valid_idx], labels[valid_idx]),
                                'calinski': calinski_harabasz_score(X_scaled[valid_idx], labels[valid_idx]),
                                'davies': davies_bouldin_score(X_scaled[valid_idx], labels[valid_idx])})
                print('已加载 DBSCAN 结果进行比较')

    if len(metrics) == 0:
        print('没有可用于比较的外部聚类结果，仅生成 KMeans 图表。')
        return

    dfm = pd.DataFrame(metrics)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    dfm.plot(x='method', y='silhouette', kind='bar',
             ax=axes[0], legend=False, color='C0')
    axes[0].set_title('Silhouette Score')
    dfm.plot(x='method', y='calinski', kind='bar',
             ax=axes[1], legend=False, color='C1')
    axes[1].set_title('Calinski-Harabasz')
    dfm.plot(x='method', y='davies', kind='bar',
             ax=axes[2], legend=False, color='C2')
    axes[2].set_title('Davies-Bouldin (lower better)')
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"对比指标图已保存: {out_file}")


def kmeans(X, K, max_iter=100, epsilon=1e-5):
    """
    手写实现KMeans聚类算法
    Input:
        X: 数据集 (numpy array)
        K: 聚类数
        max_iter: 最大迭代次数
        epsilon: 收敛阈值
    Output:
        labels: 簇标签
        centroids: 簇中心
    """
    # 1. 随机初始化 K 个簇中心
    centroids = X[np.random.choice(X.shape[0], K, replace=False)]
    prev_centroids = centroids.copy()

    for i in range(max_iter):
        # 2a. 计算每个数据点到所有簇中心的距离
        distances = np.linalg.norm(X[:, np.newaxis] - centroids, axis=2)

        # 2b. 为每个数据点分配最近的簇中心，得到簇标签
        labels = np.argmin(distances, axis=1)

        # 2c. 更新每个簇中心为其簇内所有数据点的平均值
        new_centroids = []
        for j in range(K):
            points_in_cluster = X[labels == j]
            if len(points_in_cluster) > 0:
                new_centroids.append(points_in_cluster.mean(axis=0))
            else:
                # 如果某个簇为空，随机选择一个点作为新的簇中心
                new_centroids.append(X[np.random.choice(X.shape[0])])
        new_centroids = np.array(new_centroids)

        # 2d. 计算中心点变化量 Δ = 当前中心 - 上一轮中心
        centroid_shift = np.linalg.norm(new_centroids - prev_centroids)
        if centroid_shift < epsilon:
            break

        prev_centroids = new_centroids.copy()

    # 3. 返回最终的簇标签和簇中心
    return labels, new_centroids


# 示例调用
if __name__ == "__main__":
    # 示例数据
    X = np.random.rand(100, 2)  # 100个二维数据点
    K = 3  # 聚类数

    # 调用手写实现的KMeans
    labels, centroids = kmeans(X, K)

    print("簇标签:", labels)
    print("簇中心:", centroids)


def main():
    df = load_data('data2.csv')

    feature_cols = [c for c in df.columns if c != 'CUST_ID']
    X = df[feature_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k_range = range(2, 13)
    print('\n开始 KMeans 实验...')
    results = run_kmeans_experiments(X_scaled, k_range=k_range)
    plot_selection_metrics(results, out_file='kmeans_cluster_selection.png')

    best = choose_best_by_silhouette(results)
    print(f"\n选定最佳 k (按 silhouette): {best['k']}\n")

    df_out = save_kmeans_outputs(df, X_scaled, best, out_prefix='kmeans')
    plot_cluster_overview(
        df_out, best['k'], out_file='kmeans_cluster_overview.png')

    # 尝试获取特征名（与 GMM 保持一致）
    feature_names = feature_cols[:4] if len(
        feature_cols) >= 4 else feature_cols
    # 如果列名是 Deep_Feature_* 风格则使用
    plot_feature_distributions(
        df_out, feature_names, best['k'], out_file='kmeans_feature_distributions.png')

    plot_tsne(df_out, X_scaled, best['labels'], best['k'],
              out_file='kmeans_tsne_visualization.png')

    compare_with_existing(df, X_scaled, best, out_file='combined_metrics.png')

    print('\nKMeans 实验完成。生成文件: kmeans_clustering_results.csv, kmeans_cluster_selection.png, kmeans_cluster_overview.png, kmeans_feature_distributions.png, kmeans_tsne_visualization.png, combined_metrics.png (若可用)')


if __name__ == '__main__':
    main()
