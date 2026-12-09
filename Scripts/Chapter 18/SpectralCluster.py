# -*- coding: utf-8 -*-
"""
This example illustrates spectral clustering on a nonconvex dataset.
A nearest-neighbor affinity graph is constructed from the observations and
transformed into a spectral representation, in which conventional clustering can
recover structures that are difficult to identify directly in the original feature
space.

Created on Sun Sep 20 17:58:28 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.cluster import SpectralClustering
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_moons
import matplotlib.pyplot as plt

X_moons, y_moons = make_moons(
    n_samples=500,
    noise=0.06,
    random_state=0,
)


X_scaled = StandardScaler().fit_transform(X_moons)

spectral = SpectralClustering(
    n_clusters=2,
    affinity="nearest_neighbors",
    n_neighbors=10,
    assign_labels="kmeans",
    random_state=0,
)

labels_sc = spectral.fit_predict(X_scaled)


plt.figure()
plt.scatter(X_scaled[labels_sc == 0, 0], X_scaled[labels_sc == 0, 1], s=50, marker='o', edgecolor='black', label='Cluster 1')
plt.scatter(X_scaled[labels_sc == 1, 0], X_scaled[labels_sc == 1, 1], s=50, marker='o', edgecolor='black', label='Cluster 2')
plt.legend(scatterpoints=1)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Spectral clustering")
plt.show()
