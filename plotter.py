import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import pandas as pd

class plotlip:
    def Sca(self):
        df = pd.read_csv("Mall_Customers.csv")
        self.X = df[['Annual Income (k$)', 'Spending Score (1-100)', 'Age']]
        self.Scaler = StandardScaler()
        self.X_Scaler = self.Scaler.fit_transform(self.X)

    def plot(self):
        k = []
        Inertia = []
        Silhouette = []

        for K in range(2, 11):
            KMeans_model = KMeans(n_clusters=K, n_init=10, random_state=42)
            KMeans_model.fit_predict(self.X_Scaler)
            k.append(K)
            Inertia.append(KMeans_model.inertia_)
            Silhouette.append(silhouette_score(self.X_Scaler, KMeans_model.labels_))

        plt.figure(figsize=(10,6))
        plt.plot(k, Inertia, marker="o")
        plt.title("Elbow Method (Inertia)", fontsize=16)
        plt.xlabel("Number of Clusters (K)", fontsize=14)
        plt.ylabel("Inertia", fontsize=14)
        plt.xticks(k)
        plt.grid(True)
        plt.show()

        plt.figure(figsize=(10,6))
        plt.plot(k, Silhouette, marker="o")
        plt.title("Silhouette Score by K", fontsize=16)
        plt.xlabel("Number of Clusters (K)", fontsize=14)
        plt.ylabel("Silhouette Score", fontsize=14)
        plt.xticks(k)
        plt.grid(True)
        plt.show()
