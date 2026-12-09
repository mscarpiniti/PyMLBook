# -*- coding: utf-8 -*-
"""
This example applies agglomerative hierarchical clustering using Ward linkage.
Starting with individual observations, the algorithm progressively merges clusters
according to a linkage criterion, providing a hierarchical organization of the
data that can subsequently be cut to obtain a desired number of groups.

Created on Sun Sep 20 18:04:10 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import make_moons
import matplotlib.pyplot as plt


X_moons, y_moons = make_moons(
    n_samples=500,
    noise=0.06,
    random_state=0,
)

X_scaled = StandardScaler().fit_transform(X_moons)

agg = AgglomerativeClustering(n_clusters=2, linkage="ward")
labels_agg = agg.fit_predict(X_scaled)


plt.figure()
plt.scatter(X_scaled[labels_agg == 0, 0], X_scaled[labels_agg == 0, 1], s=50, marker='o', edgecolor='black', label='Cluster 1')
plt.scatter(X_scaled[labels_agg == 1, 0], X_scaled[labels_agg == 1, 1], s=50, marker='o', edgecolor='black', label='Cluster 2')
plt.legend(scatterpoints=1)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Agglomerative clustering")
plt.show()
