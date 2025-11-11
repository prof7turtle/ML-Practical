import pandas as pd
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv('Mall_Customers.csv')
x = df.iloc[:, 3:]  # Select Annual Income and Spending Score columns
print(x.head())

# Plot unclustered data
plt.title('Unclustered Data')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.scatter(x['Annual Income (k$)'], x['Spending Score (1-100)'])
plt.show()  # ← ADD THIS

from sklearn.cluster import KMeans, AgglomerativeClustering

# Find optimal number of clusters using Elbow Method
sse = []
for k in range(1, 16):
    km = KMeans(n_clusters=k, random_state=42)
    labels = km.fit_predict(x)
    sse.append(km.inertia_)

# Plot Elbow Method
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('SSE (Inertia)')
plt.grid()
plt.plot(range(1, 16), sse, marker='.', color='r')
plt.show()  # ← ADD THIS

# Apply KMeans with 5 clusters
km = KMeans(n_clusters=5, random_state=42)
labels = km.fit_predict(x)
print("KMeans Labels:", labels)

# Plot KMeans clusters
plt.title('KMeans Clustering')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.scatter(x['Annual Income (k$)'], x['Spending Score (1-100)'], c=labels, cmap='viridis')
plt.colorbar(label='Cluster')
plt.show()  # ← ADD THIS

# Plot KMeans clusters with centroids
cent = km.cluster_centers_
plt.title('KMeans with Centroids')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.scatter(x['Annual Income (k$)'], x['Spending Score (1-100)'], c=labels, cmap='viridis')
plt.scatter(cent[:, 0], cent[:, 1], s=200, color='red', marker='X', edgecolors='black', label='Centroids')
plt.legend()
plt.show()  # ← ADD THIS

# Apply Agglomerative Clustering
agl = AgglomerativeClustering(n_clusters=5)
alabels = agl.fit_predict(x)
print("Agglomerative Labels:", alabels)

# Plot Agglomerative Clustering
plt.title('Agglomerative Clustering')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.scatter(x['Annual Income (k$)'], x['Spending Score (1-100)'], c=alabels, cmap='plasma')
plt.colorbar(label='Cluster')
plt.show()  # ← ADD THIS