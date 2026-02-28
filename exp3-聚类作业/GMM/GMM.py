import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# 设置绘图样式
plt.style.use('default')
sns.set_palette("husl")

# 读取数据
print("Loading data...")
df = pd.read_csv('data2.csv')
print(f"Data shape: {df.shape}")
print(f"Columns: {df.columns.tolist()}")

# 提取特征数据
X = df.iloc[:, 1:].values  # 跳过第一列CUST_ID
cust_ids = df.iloc[:, 0].values  # 保存客户ID

# 标准化特征数据
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 特征名称
feature_names = ['Deep_Feature_1', 'Deep_Feature_2', 'Deep_Feature_3', 'Deep_Feature_4']
feature_descriptions = {
    'Deep_Feature_1': 'Consumption Activity Factor\n(Higher = more active)',
    'Deep_Feature_2': 'Cash Flow Risk Factor\n(Higher = more reliant on cash advances)',
    'Deep_Feature_3': 'Spending Capacity Factor\n(Higher = higher spending capacity)',
    'Deep_Feature_4': 'Repayment Health Factor\n(Higher = better repayment habits)'
}

# 确定最佳聚类数量（使用多种方法）
def find_optimal_clusters(X, max_clusters=15):
    """使用多种指标确定最佳聚类数量"""
    silhouette_scores = []
    calinski_scores = []
    davies_scores = []
    bic_scores = []
    aic_scores = []
    
    cluster_range = range(2, max_clusters + 1)
    
    print("Evaluating optimal number of clusters...")
    print("-" * 80)
    print(f"{'n_clusters':<12} {'Silhouette':<12} {'Calinski':<12} {'Davies':<12} {'BIC':<12} {'AIC':<12}")
    print("-" * 80)
    
    for n_clusters in cluster_range:
        # 训练GMM模型
        gmm = GaussianMixture(n_components=n_clusters, random_state=42, 
                             covariance_type='full', n_init=10)
        gmm.fit(X)
        labels = gmm.predict(X)
        
        # 计算指标
        silhouette = silhouette_score(X, labels)
        calinski = calinski_harabasz_score(X, labels)
        davies = davies_bouldin_score(X, labels)
        bic = gmm.bic(X)
        aic = gmm.aic(X)
        
        silhouette_scores.append(silhouette)
        calinski_scores.append(calinski)
        davies_scores.append(davies)
        bic_scores.append(bic)
        aic_scores.append(aic)
        
        print(f"{n_clusters:<12} {silhouette:<12.4f} {calinski:<12.1f} "
              f"{davies:<12.4f} {bic:<12.1f} {aic:<12.1f}")
    
    return (cluster_range, silhouette_scores, calinski_scores, 
            davies_scores, bic_scores, aic_scores)

# 寻找最佳聚类数
max_clusters = 12  # 您可以调整这个值
(cluster_range, silhouette_scores, calinski_scores, 
 davies_scores, bic_scores, aic_scores) = find_optimal_clusters(X_scaled, max_clusters)

# 可视化指标以确定最佳聚类数
fig, axes = plt.subplots(2, 3, figsize=(15, 10))
fig.suptitle('Determining Optimal Number of Clusters for GMM', fontsize=16, fontweight='bold')

# 1. Silhouette Score
axes[0, 0].plot(cluster_range, silhouette_scores, 'o-', linewidth=2, markersize=8)
axes[0, 0].set_xlabel('Number of Clusters')
axes[0, 0].set_ylabel('Silhouette Score')
axes[0, 0].set_title('Silhouette Score (Higher is better)')
axes[0, 0].grid(True, alpha=0.3)
axes[0, 0].axvline(x=cluster_range[np.argmax(silhouette_scores)], color='red', linestyle='--', alpha=0.7)

# 2. Calinski-Harabasz Score
axes[0, 1].plot(cluster_range, calinski_scores, 's-', linewidth=2, markersize=8, color='green')
axes[0, 1].set_xlabel('Number of Clusters')
axes[0, 1].set_ylabel('Calinski-Harabasz Score')
axes[0, 1].set_title('Calinski-Harabasz Score (Higher is better)')
axes[0, 1].grid(True, alpha=0.3)
axes[0, 1].axvline(x=cluster_range[np.argmax(calinski_scores)], color='red', linestyle='--', alpha=0.7)

# 3. Davies-Bouldin Score
axes[0, 2].plot(cluster_range, davies_scores, '^-', linewidth=2, markersize=8, color='orange')
axes[0, 2].set_xlabel('Number of Clusters')
axes[0, 2].set_ylabel('Davies-Bouldin Score')
axes[0, 2].set_title('Davies-Bouldin Score (Lower is better)')
axes[0, 2].grid(True, alpha=0.3)
axes[0, 2].axvline(x=cluster_range[np.argmin(davies_scores)], color='red', linestyle='--', alpha=0.7)

# 4. BIC Score
axes[1, 0].plot(cluster_range, bic_scores, 'D-', linewidth=2, markersize=8, color='purple')
axes[1, 0].set_xlabel('Number of Clusters')
axes[1, 0].set_ylabel('BIC Score')
axes[1, 0].set_title('Bayesian Information Criterion (Lower is better)')
axes[1, 0].grid(True, alpha=0.3)
axes[1, 0].axvline(x=cluster_range[np.argmin(bic_scores)], color='red', linestyle='--', alpha=0.7)

# 5. AIC Score
axes[1, 1].plot(cluster_range, aic_scores, 'v-', linewidth=2, markersize=8, color='brown')
axes[1, 1].set_xlabel('Number of Clusters')
axes[1, 1].set_ylabel('AIC Score')
axes[1, 1].set_title('Akaike Information Criterion (Lower is better)')
axes[1, 1].grid(True, alpha=0.3)
axes[1, 1].axvline(x=cluster_range[np.argmin(aic_scores)], color='red', linestyle='--', alpha=0.7)

# 6. 综合建议
axes[1, 2].axis('off')
best_silhouette = cluster_range[np.argmax(silhouette_scores)]
best_calinski = cluster_range[np.argmax(calinski_scores)]
best_davies = cluster_range[np.argmin(davies_scores)]
best_bic = cluster_range[np.argmin(bic_scores)]
best_aic = cluster_range[np.argmin(aic_scores)]

recommendation_text = (
    f"Recommendations:\n\n"
    f"• Silhouette: {best_silhouette} clusters\n"
    f"• Calinski: {best_calinski} clusters\n"
    f"• Davies: {best_davies} clusters\n"
    f"• BIC: {best_bic} clusters\n"
    f"• AIC: {best_aic} clusters\n\n"
    f"Suggested range: {min(best_silhouette, best_calinski, best_davies, best_bic, best_aic)}"
    f" to {max(best_silhouette, best_calinski, best_davies, best_bic, best_aic)} clusters"
)

axes[1, 2].text(0.1, 0.5, recommendation_text, fontsize=12, 
                verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig('gmm_cluster_selection.png', dpi=300, bbox_inches='tight')
plt.show()

# 根据建议选择聚类数（这里以Silhouette分数最高为准）
optimal_clusters = best_silhouette
print(f"\n" + "=" * 80)
print(f"SELECTED OPTIMAL NUMBER OF CLUSTERS: {optimal_clusters}")
print("=" * 80)

# 使用最佳聚类数训练GMM模型
print(f"\nTraining GMM with {optimal_clusters} clusters...")
gmm = GaussianMixture(n_components=optimal_clusters, random_state=42, 
                     covariance_type='full', n_init=10)
gmm.fit(X_scaled)
labels = gmm.predict(X_scaled)
probabilities = gmm.predict_proba(X_scaled)

# 计算指标
silhouette = silhouette_score(X_scaled, labels)
calinski = calinski_harabasz_score(X_scaled, labels)
davies = davies_bouldin_score(X_scaled, labels)

print(f"\nGMM Clustering Results:")
print(f"Silhouette Score: {silhouette:.4f}")
print(f"Calinski-Harabasz Score: {calinski:.1f}")
print(f"Davies-Bouldin Score: {davies:.4f}")
print(f"Log-Likelihood: {gmm.score(X_scaled):.2f}")
print(f"Converged: {gmm.converged_}")

# 添加聚类标签到原始数据
df['Cluster'] = labels
df['Cluster_Probability'] = np.max(probabilities, axis=1)  # 最大后验概率

# 保存结果
df.to_csv('gmm_clustering_results.csv', index=False)
print(f"\nClustering results saved to 'gmm_clustering_results.csv'")

# 可视化分析 - 第一部分：聚类概览
print("\n" + "=" * 80)
print("CLUSTER ANALYSIS AND VISUALIZATION")
print("=" * 80)

# 1. 聚类大小分布
plt.figure(figsize=(12, 6))
cluster_counts = df['Cluster'].value_counts().sort_index()
colors = plt.cm.Set3(np.linspace(0, 1, optimal_clusters))

plt.subplot(1, 2, 1)
bars = plt.bar(range(optimal_clusters), cluster_counts.values, color=colors, edgecolor='black')
plt.xlabel('Cluster Label')
plt.ylabel('Number of Customers')
plt.title(f'Cluster Size Distribution (Total: {len(df)} customers)')
plt.xticks(range(optimal_clusters))

# 在柱状图上添加数字
for bar, count in zip(bars, cluster_counts.values):
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height + 20,
             f'{count}\n({count/len(df)*100:.1f}%)',
             ha='center', va='bottom', fontsize=9)

plt.subplot(1, 2, 2)
# 聚类后验概率分布
plt.hist(df['Cluster_Probability'], bins=30, edgecolor='black', alpha=0.7)
plt.xlabel('Maximum Posterior Probability')
plt.ylabel('Frequency')
plt.title('Distribution of Cluster Assignment Confidence')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('gmm_cluster_overview.png', dpi=300, bbox_inches='tight')
plt.show()

# 2. 特征均值对比（按聚类）
print("\nCluster Characteristics (Feature Means):")
print("-" * 100)
print(f"{'Cluster':<10} {'Count':<10} {'Deep_Feature_1':<15} {'Deep_Feature_2':<15} "
      f"{'Deep_Feature_3':<15} {'Deep_Feature_4':<15}")
print("-" * 100)

cluster_stats = []
for cluster in sorted(df['Cluster'].unique()):
    cluster_data = df[df['Cluster'] == cluster]
    count = len(cluster_data)
    mean_f1 = cluster_data['Deep_Feature_1'].mean()
    mean_f2 = cluster_data['Deep_Feature_2'].mean()
    mean_f3 = cluster_data['Deep_Feature_3'].mean()
    mean_f4 = cluster_data['Deep_Feature_4'].mean()
    
    cluster_stats.append({
        'cluster': cluster,
        'count': count,
        'mean_f1': mean_f1,
        'mean_f2': mean_f2,
        'mean_f3': mean_f3,
        'mean_f4': mean_f4
    })
    
    print(f"{cluster:<10} {count:<10} {mean_f1:<15.4f} {mean_f2:<15.4f} "
          f"{mean_f3:<15.4f} {mean_f4:<15.4f}")

# 创建特征均值热图
cluster_stats_df = pd.DataFrame(cluster_stats)
fig, axes = plt.subplots(1, 2, figsize=(16, 6))

# 左侧：特征均值热图
cluster_means = cluster_stats_df[['mean_f1', 'mean_f2', 'mean_f3', 'mean_f4']].values
im = axes[0].imshow(cluster_means.T, aspect='auto', cmap='RdBu_r')
axes[0].set_xlabel('Cluster')
axes[0].set_ylabel('Deep Feature')
axes[0].set_title('Mean Feature Values by Cluster')
axes[0].set_xticks(range(optimal_clusters))
axes[0].set_yticks(range(4))
axes[0].set_xticklabels([f'Cluster {i}' for i in range(optimal_clusters)])
axes[0].set_yticklabels(feature_names)
plt.colorbar(im, ax=axes[0], label='Feature Value')

# 右侧：特征标准化对比（Z-score）
axes[1].axis('off')
comparison_text = "Cluster Characteristics Interpretation:\n\n"
for i, stats in enumerate(cluster_stats):
    comparison_text += f"Cluster {i} ({stats['count']} customers, {stats['count']/len(df)*100:.1f}%):\n"
    
    # 分析每个特征
    if stats['mean_f1'] > 0:
        comparison_text += f"  • High consumption activity (active users)\n"
    else:
        comparison_text += f"  • Low consumption activity (inactive users)\n"
    
    if stats['mean_f2'] > 0:
        comparison_text += f"  • High cash advance reliance (financial risk)\n"
    else:
        comparison_text += f"  • Low cash advance reliance (financial stability)\n"
    
    if stats['mean_f3'] > 0:
        comparison_text += f"  • High spending capacity (premium users)\n"
    else:
        comparison_text += f"  • Low spending capacity (basic users)\n"
    
    if stats['mean_f4'] > 0:
        comparison_text += f"  • Good repayment habits (healthy accounts)\n"
    else:
        comparison_text += f"  • Poor repayment habits (risky accounts)\n"
    
    comparison_text += "\n"

axes[1].text(0, 0.95, comparison_text, fontsize=10, 
            verticalalignment='top', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.3))

plt.tight_layout()
plt.savefig('gmm_cluster_characteristics.png', dpi=300, bbox_inches='tight')
plt.show()

# 3. 每个聚类的详细特征分布（小提琴图）
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Feature Distributions by Cluster', fontsize=16, fontweight='bold')

for idx, (feature, ax) in enumerate(zip(feature_names, axes.flatten())):
    data_for_plot = []
    cluster_labels_for_plot = []
    
    for cluster in sorted(df['Cluster'].unique()):
        cluster_data = df[df['Cluster'] == cluster][feature].values
        data_for_plot.append(cluster_data)
        cluster_labels_for_plot.append(f'Cluster {cluster}')
    
    # 创建小提琴图
    parts = ax.violinplot(data_for_plot, showmeans=True, showmedians=True)
    
    # 美化小提琴图
    for pc in parts['bodies']:
        pc.set_facecolor('#D43F3A')
        pc.set_edgecolor('black')
        pc.set_alpha(0.7)
    
    parts['cmeans'].set_color('yellow')
    parts['cmedians'].set_color('green')
    
    ax.set_xlabel('Cluster')
    ax.set_ylabel('Feature Value')
    ax.set_title(f'{feature}\n{feature_descriptions[feature]}')
    ax.set_xticks(range(1, optimal_clusters + 1))
    ax.set_xticklabels([f'Cluster {i}' for i in range(optimal_clusters)])
    ax.grid(True, alpha=0.3)
    
    # 添加每个聚类的平均值线
    for i, cluster in enumerate(sorted(df['Cluster'].unique())):
        mean_val = df[df['Cluster'] == cluster][feature].mean()
        ax.axhline(y=mean_val, xmin=(i+0.7)/optimal_clusters, xmax=(i+1.3)/optimal_clusters, 
                  color='red', linestyle='--', alpha=0.7)

plt.tight_layout()
plt.savefig('gmm_feature_distributions.png', dpi=300, bbox_inches='tight')
plt.show()

# 4. 每个聚类的雷达图（特征对比）
fig, axes = plt.subplots(2, (optimal_clusters + 1) // 2, figsize=(20, 12))
fig.suptitle('Radar Charts: Feature Profiles for Each Cluster', fontsize=16, fontweight='bold')

if optimal_clusters % 2 != 0:
    axes = axes.flatten()
else:
    axes = axes.flatten()

# 创建雷达图
angles = np.linspace(0, 2 * np.pi, 4, endpoint=False).tolist()
angles += angles[:1]  # 闭合多边形

for i, cluster in enumerate(sorted(df['Cluster'].unique())):
    if i < len(axes):
        ax = axes[i]
        
        # 获取该聚类的特征均值
        cluster_data = df[df['Cluster'] == cluster]
        values = [
            cluster_data['Deep_Feature_1'].mean(),
            cluster_data['Deep_Feature_2'].mean(),
            cluster_data['Deep_Feature_3'].mean(),
            cluster_data['Deep_Feature_4'].mean()
        ]
        values += values[:1]  # 闭合多边形
        
        # 创建雷达图
        ax.plot(angles, values, 'o-', linewidth=2)
        ax.fill(angles, values, alpha=0.25)
        
        # 设置标签
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(['Consumption\nActivity', 'Cash Flow\nRisk', 
                           'Spending\nCapacity', 'Repayment\nHealth'])
        
        # 设置y轴范围
        all_means = [stats['mean_f1'] for stats in cluster_stats] + \
                   [stats['mean_f2'] for stats in cluster_stats] + \
                   [stats['mean_f3'] for stats in cluster_stats] + \
                   [stats['mean_f4'] for stats in cluster_stats]
        
        y_min = min(all_means) * 1.1 if min(all_means) < 0 else min(all_means) * 0.9
        y_max = max(all_means) * 1.1 if max(all_means) > 0 else max(all_means) * 0.9
        
        ax.set_ylim(y_min, y_max)
        ax.set_title(f'Cluster {cluster}\n({len(cluster_data)} customers, {len(cluster_data)/len(df)*100:.1f}%)')
        ax.grid(True)
        
        # 添加0参考线
        ax.axhline(y=0, color='gray', linestyle='-', alpha=0.3)

# 隐藏多余的子图
for i in range(optimal_clusters, len(axes)):
    axes[i].axis('off')

plt.tight_layout()
plt.savefig('gmm_radar_charts.png', dpi=300, bbox_inches='tight')
plt.show()

# 5. 2D投影可视化（使用t-SNE或PCA）
print("\nCreating 2D visualization using t-SNE...")

try:
    from sklearn.manifold import TSNE
    
    # 使用t-SNE降维
    tsne = TSNE(n_components=2, random_state=42, perplexity=30)
    X_tsne = tsne.fit_transform(X_scaled)
    
    plt.figure(figsize=(14, 10))
    
    # 创建散点图
    scatter = plt.scatter(X_tsne[:, 0], X_tsne[:, 1], 
                         c=labels, cmap='tab20', s=20, alpha=0.6, edgecolors='w', linewidth=0.5)
    
    plt.xlabel('t-SNE Component 1')
    plt.ylabel('t-SNE Component 2')
    plt.title(f't-SNE Visualization of GMM Clusters (n_clusters={optimal_clusters})')
    
    # 添加聚类中心（在t-SNE空间中）
    for cluster in range(optimal_clusters):
        cluster_points = X_tsne[labels == cluster]
        if len(cluster_points) > 0:
            center = cluster_points.mean(axis=0)
            plt.scatter(center[0], center[1], s=300, c='red', marker='X', 
                       edgecolors='black', linewidth=2, label=f'Center {cluster}' if cluster == 0 else "")
    
    # 添加图例
    legend1 = plt.legend(*scatter.legend_elements(), title="Clusters", 
                        loc="upper right", bbox_to_anchor=(1.15, 1))
    plt.gca().add_artist(legend1)
    
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('gmm_tsne_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    
except ImportError:
    print("t-SNE not available, using PCA instead...")
    from sklearn.decomposition import PCA
    
    # 使用PCA降维
    pca = PCA(n_components=2, random_state=42)
    X_pca = pca.fit_transform(X_scaled)
    
    plt.figure(figsize=(14, 10))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], 
                         c=labels, cmap='tab20', s=20, alpha=0.6, edgecolors='w', linewidth=0.5)
    
    plt.xlabel(f'PC1 (Variance: {pca.explained_variance_ratio_[0]*100:.1f}%)')
    plt.ylabel(f'PC2 (Variance: {pca.explained_variance_ratio_[1]*100:.1f}%)')
    plt.title(f'PCA Visualization of GMM Clusters (n_clusters={optimal_clusters})')
    
    plt.legend(*scatter.legend_elements(), title="Clusters", 
               loc="upper right", bbox_to_anchor=(1.15, 1))
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('gmm_pca_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()

# 6. 业务解释和客户细分建议
print("\n" + "=" * 80)
print("BUSINESS INTERPRETATION AND CUSTOMER SEGMENTATION RECOMMENDATIONS")
print("=" * 80)

# 为每个聚类创建业务描述
business_segments = []
for cluster in sorted(df['Cluster'].unique()):
    cluster_data = df[df['Cluster'] == cluster]
    size = len(cluster_data)
    percentage = size / len(df) * 100
    
    # 计算特征的平均Z-score
    f1_mean = cluster_data['Deep_Feature_1'].mean()
    f2_mean = cluster_data['Deep_Feature_2'].mean()
    f3_mean = cluster_data['Deep_Feature_3'].mean()
    f4_mean = cluster_data['Deep_Feature_4'].mean()
    
    # 确定客户类型
    segment_type = []
    
    if f1_mean > 0.5:
        segment_type.append("Active Users")
    elif f1_mean < -0.5:
        segment_type.append("Inactive Users")
    
    if f2_mean > 0.5:
        segment_type.append("Cash Advance Dependent")
    elif f2_mean < -0.5:
        segment_type.append("Financially Stable")
    
    if f3_mean > 0.5:
        segment_type.append("High Spenders")
    elif f3_mean < -0.5:
        segment_type.append("Low Spenders")
    
    if f4_mean > 0.5:
        segment_type.append("Good Repayers")
    elif f4_mean < -0.5:
        segment_type.append("Poor Repayers")
    
    if not segment_type:
        segment_type.append("Average Users")
    
    segment_name = " & ".join(segment_type)
    
    # 创建业务建议
    recommendations = []
    if f1_mean < -0.3:
        recommendations.append("Target with activation campaigns")
    if f2_mean > 0.3:
        recommendations.append("Monitor for financial stress")
    if f3_mean > 0.3:
        recommendations.append("Offer premium products")
    if f4_mean < -0.3:
        recommendations.append("Implement payment reminders")
    
    business_segments.append({
        'cluster': cluster,
        'size': size,
        'percentage': percentage,
        'segment_name': segment_name,
        'characteristics': f"F1={f1_mean:.2f}, F2={f2_mean:.2f}, F3={f3_mean:.2f}, F4={f4_mean:.2f}",
        'recommendations': "; ".join(recommendations) if recommendations else "Maintain current strategy"
    })
    
    print(f"\nSegment {cluster}: {segment_name}")
    print(f"  Size: {size} customers ({percentage:.1f}%)")
    print(f"  Characteristics: {business_segments[-1]['characteristics']}")
    print(f"  Recommendations: {business_segments[-1]['recommendations']}")

# 保存业务细分报告
business_segments_df = pd.DataFrame(business_segments)
business_segments_df.to_csv('gmm_business_segments.csv', index=False)
print(f"\nBusiness segmentation report saved to 'gmm_business_segments.csv'")

print("\n" + "=" * 80)
print("ANALYSIS COMPLETE!")
print(f"✓ Optimal clusters identified: {optimal_clusters}")
print(f"✓ Clustering metrics calculated")
print(f"✓ Multiple visualizations created")
print(f"✓ Business interpretations generated")
print(f"✓ Results saved to CSV files")
print("=" * 80)