import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA
from scipy.cluster.hierarchy import dendrogram
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import linkage
import pandas as pd
import numpy as np

# 可视化方法实现


def plot_selection_metrics(results, out_file='hc_cluster_selection.png'):
    ks = [r['k'] for r in results]
    sil = [r['silhouette'] for r in results]

    plt.figure(figsize=(8, 6))
    plt.plot(ks, sil, 'o-', label='Silhouette Score')
    plt.title('Cluster Selection Metrics')
    plt.xlabel('Number of Clusters')
    plt.ylabel('Silhouette Score')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"聚类选择图已保存: {out_file}")


def plot_cluster_overview(df_out, k, out_file='hc_cluster_overview.png'):
    counts = df_out['Cluster'].value_counts().sort_index()
    colors = plt.cm.Set3(np.linspace(0, 1, k))

    plt.figure(figsize=(8, 6))
    bars = plt.bar(range(k), counts.values, color=colors, edgecolor='black')
    plt.xlabel('Cluster')
    plt.ylabel('Number of Samples')
    plt.title('Cluster Size Distribution')
    plt.xticks(range(k))

    for bar, c in zip(bars, counts.values):
        plt.text(bar.get_x() + bar.get_width()/2., c + 2, f'{c}\n({c/len(df_out)*100:.1f}%)',
                 ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"聚类概览图已保存: {out_file}")


def plot_feature_distributions(df_out, feature_names, k, out_file='hc_feature_distributions.png'):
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


def plot_tsne(df_out, X_scaled, labels, k, out_file='hc_tsne_visualization.png'):
    try:
        X2 = TSNE(n_components=2, random_state=42,
                  perplexity=30).fit_transform(X_scaled)
        method = 't-SNE'
    except Exception:
        X2 = PCA(n_components=2, random_state=42).fit_transform(X_scaled)
        method = 'PCA'

    plt.figure(figsize=(12, 9))
    scatter = plt.scatter(X2[:, 0], X2[:, 1], c=labels, cmap='tab20',
                          s=20, alpha=0.7, edgecolors='w', linewidth=0.4)
    plt.title(f'{method} Visualization of Clusters (k={k})')
    plt.xlabel('Dim 1')
    plt.ylabel('Dim 2')
    plt.legend(*scatter.legend_elements(), title='Clusters',
               loc='upper right', bbox_to_anchor=(1.15, 1))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"二维投影图已保存: {out_file}")

# 封装层次聚类实验


def run_hierarchical_clustering(X, method='ward', k_range=range(2, 13)):
    results = []
    Z = linkage(X, method=method)
    for k in k_range:
        model = AgglomerativeClustering(n_clusters=k, linkage=method)
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels)
        results.append({'k': k, 'silhouette': sil, 'labels': labels})
        print(f"K={k}, Silhouette={sil:.4f}")
    return results, Z

# 主函数


def main():
    # 读取数据
    df = pd.read_csv("data2.csv")
    feature_cols = [c for c in df.columns if c != "CUST_ID"]
    X = df[feature_cols].values

    # 标准化
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # 运行层次聚类实验
    method = 'ward'  # 可选 'ward', 'average', 'complete'
    print(f"\n===== {method.capitalize()} linkage =====")
    results, Z = run_hierarchical_clustering(X_scaled, method=method)

    # 选择最佳 k
    best = max(results, key=lambda r: r['silhouette'])
    print(f"\n选定最佳 k (按 silhouette): {best['k']}")

    # 保存结果
    df_out = df.copy()
    df_out['Cluster'] = best['labels']

    # 可视化
    plot_selection_metrics(
        results, out_file=f'hc_{method}_cluster_selection.png')
    plot_cluster_overview(
        df_out, best['k'], out_file=f'hc_{method}_cluster_overview.png')

    feature_names = feature_cols[:4] if len(
        feature_cols) >= 4 else feature_cols
    plot_feature_distributions(
        df_out, feature_names, best['k'], out_file=f'hc_{method}_feature_distributions.png')
    plot_tsne(df_out, X_scaled, best['labels'], best['k'],
              out_file=f'hc_{method}_tsne_visualization.png')

    # 绘制树状图
    plt.figure(figsize=(12, 8))
    dendrogram(Z, truncate_mode='lastp',
               p=best['k'], leaf_rotation=45., leaf_font_size=12., show_contracted=True)
    plt.title(f"Dendrogram ({method.capitalize()} linkage, k={best['k']})")
    plt.xlabel("Cluster Size")
    plt.ylabel("Distance")
    plt.tight_layout()
    plt.savefig(f'hc_{method}_dendrogram.png', dpi=300, bbox_inches='tight')
    print(f"树状图已保存: hc_{method}_dendrogram.png")


if __name__ == "__main__":
    main()
