# -*- coding: utf-8 -*-
"""
This example compares K-means, DBSCAN, spectral clustering, and Gaussian Mixture
Models (GMMs) on a two-moons dataset.
The experiment highlights how different clustering assumptions lead to different
partitions and shows why methods based on density or graph structure can outperform
centroid- or Gaussian-based approaches when clusters have strongly nonconvex shapes.

Created on Sun Sep 20 17:57:18 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""


import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN, KMeans, SpectralClustering
from sklearn.datasets import make_moons
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler


X, y_true = make_moons(
    n_samples=500,
    noise=0.06,
    random_state=0,
)
X_scaled = StandardScaler().fit_transform(X)

models = {
    "K-means": KMeans(n_clusters=2, n_init=10, random_state=0),
    "DBSCAN": DBSCAN(eps=0.25, min_samples=5),
    "Spectral": SpectralClustering(
        n_clusters=2, affinity="nearest_neighbors",
        n_neighbors=10, random_state=0,
    ),
    "GMM": GaussianMixture(n_components=2, n_init=5, random_state=0),
}


for name, model in models.items():
    labels = model.fit_predict(X_scaled)
    plt.figure()
    plt.scatter(X_scaled[labels == 0, 0], X_scaled[labels == 0, 1], s=50, marker='o', edgecolor='black', label='Cluster 1')
    plt.scatter(X_scaled[labels == 1, 0], X_scaled[labels == 1, 1], s=50, marker='o', edgecolor='black', label='Cluster 2')
    plt.legend(scatterpoints=1)
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.title(name)
    plt.show()
