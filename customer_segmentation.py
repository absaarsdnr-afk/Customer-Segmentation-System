# =========================
# 1. IMPORT LIBRARIES
# =========================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
import scipy.cluster.hierarchy as sch

# =========================
# 2. LOAD DATASET
# =========================
dataset = pd.read_csv("mall_customer.csv")# Select features (Annual Income & Spending Score)
X = dataset.iloc[:, [3, 4]].values

# =========================
# 3. K-MEANS CLUSTERING
# =========================
print("\n--- K-MEANS CLUSTERING ---")

wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, init='k-means++', random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.figure()
plt.plot(range(1, 11), wcss)
plt.title('Elbow Method')
plt.xlabel('Number of clusters')
plt.ylabel('WCSS')
plt.show()

kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_kmeans = kmeans.fit_predict(X)

plt.figure()
plt.scatter(X[y_kmeans == 0, 0], X[y_kmeans == 0, 1], s=100, c='red')
plt.scatter(X[y_kmeans == 1, 0], X[y_kmeans == 1, 1], s=100, c='blue')
plt.scatter(X[y_kmeans == 2, 0], X[y_kmeans == 2, 1], s=100, c='green')
plt.scatter(X[y_kmeans == 3, 0], X[y_kmeans == 3, 1], s=100, c='cyan')
plt.scatter(X[y_kmeans == 4, 0], X[y_kmeans == 4, 1], s=100, c='magenta')
plt.scatter(kmeans.cluster_centers_[:, 0], kmeans.cluster_centers_[:, 1], s=300, c='yellow')

plt.title('K-Means Clustering')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.show()

# =========================
# 4. HIERARCHICAL CLUSTERING
# =========================
print("\n--- HIERARCHICAL CLUSTERING ---")

plt.figure()
sch.dendrogram(sch.linkage(X, method='ward'))
plt.title('Dendrogram')
plt.xlabel('Customers')
plt.ylabel('Distance')
plt.show()

hc = AgglomerativeClustering(n_clusters=5, linkage='ward')
y_hc = hc.fit_predict(X)

plt.figure()
plt.scatter(X[y_hc == 0, 0], X[y_hc == 0, 1], s=100, c='red')
plt.scatter(X[y_hc == 1, 0], X[y_hc == 1, 1], s=100, c='blue')
plt.scatter(X[y_hc == 2, 0], X[y_hc == 2, 1], s=100, c='green')
plt.scatter(X[y_hc == 3, 0], X[y_hc == 3, 1], s=100, c='cyan')
plt.scatter(X[y_hc == 4, 0], X[y_hc == 4, 1], s=100, c='magenta')

plt.title('Hierarchical Clustering')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.show()

# =========================
# 5. DBSCAN CLUSTERING
# =========================
print("\n--- DBSCAN CLUSTERING ---")

sc = StandardScaler()
X_scaled = sc.fit_transform(X)

db = DBSCAN(eps=0.5, min_samples=5)
y_db = db.fit_predict(X_scaled)

plt.figure()
plt.scatter(X[:, 0], X[:, 1], c=y_db, cmap='rainbow', s=100)
plt.title('DBSCAN Clustering')
plt.xlabel('Annual Income')
plt.ylabel('Spending Score')
plt.show()

# =========================
# 6. COMPARISON
# =========================
print("\n--- COMPARISON (Silhouette Score) ---")

print("K-Means:", silhouette_score(X, y_kmeans))
print("Hierarchical:", silhouette_score(X, y_hc))

if len(set(y_db)) > 1:
    print("DBSCAN:", silhouette_score(X_scaled, y_db))
else:
    print("DBSCAN: Cannot compute silhouette score")