from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.mixture import GaussianMixture
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import os
import warnings
warnings.filterwarnings('ignore')


def load_original(path='manbaout1/data/rawdata.csv'):
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c != 'CUST_ID']
    X = df[feature_cols].copy()
    # drop non-numeric if any
    X = X.select_dtypes(include=[np.number])
    # Impute missing values with median
    if X.isnull().any().any():
        imputer = SimpleImputer(strategy='median')
        X[:] = imputer.fit_transform(X)
    return df[['CUST_ID']], X


def load_reduced(path='data2.csv'):
    df = pd.read_csv(path)
    feature_cols = [c for c in df.columns if c != 'CUST_ID']
    X = df[feature_cols].copy()
    return df[['CUST_ID']], X


def evaluate_clustering(X, method='kmeans', k=4, random_state=42):
    Xs = StandardScaler().fit_transform(X)
    if method == 'kmeans':
        km = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = km.fit_predict(Xs)
        extra = {}
    elif method == 'gmm':
        gmm = GaussianMixture(
            n_components=k, random_state=random_state, covariance_type='full', n_init=5)
        gmm.fit(Xs)
        labels = gmm.predict(Xs)
        extra = {'bic': gmm.bic(Xs), 'aic': gmm.aic(Xs)}
    else:
        raise ValueError('Unsupported method')

    sil = silhouette_score(Xs, labels)
    cal = calinski_harabasz_score(Xs, labels)
    dav = davies_bouldin_score(Xs, labels)

    metrics = {'silhouette': sil, 'calinski': cal, 'davies': dav}
    metrics.update(extra)
    return metrics, labels


def find_best_k(X, method='kmeans', k_range=range(2, 13)):
    best_k = None
    best_sil = -1
    results = []
    for k in k_range:
        m, _ = evaluate_clustering(X, method=method, k=k)
        m['k'] = k
        results.append(m)
        if m['silhouette'] > best_sil:
            best_sil = m['silhouette']
            best_k = k
    return best_k, pd.DataFrame(results)


def compare(original_X, reduced_X, methods=['kmeans', 'gmm'], k_range=range(2, 13)):
    summary = []
    for name, X in [('original', original_X), ('reduced', reduced_X)]:
        for method in methods:
            best_k, dfm = find_best_k(X, method=method, k_range=k_range)
            best_row = dfm[dfm['k'] == best_k].iloc[0].to_dict()
            best_row.update({'data': name, 'method': method})
            summary.append(best_row)

    summary_df = pd.DataFrame(summary)
    return summary_df


def plot_summary(summary_df, out_file='dim_reduction_comparison.png'):
    # pivot for plotting
    import seaborn as sns
    sns.set_style('whitegrid')
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for i, metric in enumerate(['silhouette', 'calinski', 'davies']):
        ax = axes[i]
        sns.barplot(x='method', y=metric, hue='data', data=summary_df, ax=ax)
        ax.set_title(metric)
    plt.tight_layout()
    plt.savefig(out_file, dpi=300, bbox_inches='tight')
    print(f"降维对比图已保存: {out_file}")


def main():
    print('加载原始数据与降维后数据...')
    _, orig_X = load_original()
    _, red_X = load_reduced()

    print(f'原始特征维度: {orig_X.shape}, 降维后维度: {red_X.shape}')

    summary = compare(orig_X, red_X, methods=[
                      'kmeans', 'gmm'], k_range=range(2, 13))
    print('\n比较结果（按各方法下最佳 silhouette 对比）:')
    print(summary[['data', 'method', 'k', 'silhouette', 'calinski', 'davies']])

    summary.to_csv('dim_reduction_comparison_summary.csv', index=False)
    plot_summary(summary, out_file='dim_reduction_comparison.png')


if __name__ == '__main__':
    main()
