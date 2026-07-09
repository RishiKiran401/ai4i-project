import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

class OperationalRegimeClusterer(BaseEstimator, TransformerMixin):
    """
    Custom Transformer that applies PCA to reduce collinearity,
    determines the optimal K-Means clusters via Silhouette Score,
    and appends the resulting Cluster IDs to the feature matrix.
    """
    def __init__(self, max_clusters=5, random_state=42):
        self.max_clusters = max_clusters
        self.random_state = random_state
        # We use 2 components assuming the 2 highly collinear pairs dominate variance
        self.pca = PCA(n_components=2, random_state=random_state)
        self.best_kmeans = None
        self.optimal_k = None

    def fit(self, X, y=None):
        # [Hour 1] Implement PCA
        X_pca = self.pca.fit_transform(X)

        # [Hour 2] Implement K-Means and dynamically select optimal K
        print("Evaluating K-Means Silhouette Scores...")
        best_score = -1

        for k in range(2, self.max_clusters + 1):
            kmeans = KMeans(n_clusters=k, random_state=self.random_state, n_init='auto')
            cluster_labels = kmeans.fit_predict(X_pca)
            score = silhouette_score(X_pca, cluster_labels)
            
            print(f" -> K={k}: Silhouette Score = {score:.4f}")

            if score > best_score:
                best_score = score
                self.optimal_k = k
                self.best_kmeans = kmeans
                
        print(f"Optimal operational regimes (K) selected: {self.optimal_k}\n")
        return self

    def transform(self, X):
        # [Hour 3] Execute PCA, Cluster, and append Cluster IDs
        X_pca = self.pca.transform(X)
        cluster_ids = self.best_kmeans.predict(X_pca)
        
        # Append the new cluster column to the original feature matrix
        X_transformed = np.column_stack((X, cluster_ids))
        return X_transformed

def main():
    print("Loading AI4I 2020 dataset for clustering...")
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00601/ai4i2020.csv"
    df = pd.read_csv(url)

    # Isolate the continuous features showing high collinearity
    continuous_features = [
        'Air temperature [K]', 
        'Process temperature [K]', 
        'Rotational speed [rpm]', 
        'Torque [Nm]'
    ]
    
    # Extract and scale the data prior to PCA
    X_raw = df[continuous_features].values
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    print("Executing Custom Clusterer Pipeline...\n")
    clusterer = OperationalRegimeClusterer(max_clusters=6)
    
    # Fit the clusterer and transform the dataset
    X_final = clusterer.fit_transform(X_scaled)
    
    print("Transformation Complete!")
    print(f"Original Feature Matrix Shape: {X_scaled.shape}")
    print(f"New Feature Matrix Shape (with Cluster IDs): {X_final.shape}")
    
    # Display a sample of the new matrix
    print("\nSample Output (First 5 rows):")
    print("[Air Temp, Process Temp, Rot Speed, Torque, Cluster ID]")
    print(np.round(X_final[:5], 2))

if __name__ == "__main__":
    main()