# -*- coding: utf-8 -*-
"""
This example illustrates the K-means clustering algorithm on a synthetic dataset
containing compact groups of observations.
The data are standardized before clustering, and the resulting assignments,
 centroids, and within-cluster sum of squares are inspected to show how K-means
 partitions the feature space around a prescribed number of prototypes.

Created on Sun Sep 20 17:22:29 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X_blobs, y_blobs = make_blobs(
    n_samples=1000,
    n_features=2,
    centers=3,
    cluster_std=0.5,
    random_state=0,
)


plt.figure()
plt.scatter(X_blobs[:, 0], X_blobs[:, 1], c='white', marker='o', edgecolor='black', s=50)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("Original data")
plt.show()


pipe = make_pipeline(
    StandardScaler(),
    KMeans(n_clusters=3, n_init=10, random_state=0),
)
labels_km = pipe.fit_predict(X_blobs)

kmeans = pipe.named_steps["kmeans"]
centers_scaled = kmeans.cluster_centers_
print("Inertia:", kmeans.inertia_)

X_scaled = StandardScaler().fit_transform(X_blobs)


plt.figure()
plt.scatter(X_scaled[labels_km == 0, 0], X_scaled[labels_km == 0, 1], s=50, marker='o', edgecolor='black', label='Cluster 1')
plt.scatter(X_scaled[labels_km == 1, 0], X_scaled[labels_km == 1, 1], s=50, marker='o', edgecolor='black', label='Cluster 2')
plt.scatter(X_scaled[labels_km == 2, 0], X_scaled[labels_km == 2, 1], s=50, marker='o', edgecolor='black', label='Cluster 3')
plt.scatter(centers_scaled[:, 0], centers_scaled[:, 1], s=100, marker='s', c='red', edgecolor='black', label='Centroids')
plt.legend(scatterpoints=1)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("K-means clustering")
plt.show()




# %% Selecting the number of clusters

"""
This example investigates how the number of clusters can be selected for K-means.
The algorithm is fitted for several values of (k), and the corresponding
inertia values are compared to identify a possible elbow beyond which increasing
the number of clusters provides only limited additional reduction in within-cluster
dispersion.
"""

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

X_scaled = StandardScaler().fit_transform(X_blobs)

inertias = []
k_values = range(1, 11)

for k in k_values:
    model = KMeans(n_clusters=k, n_init=10, random_state=0)
    model.fit(X_scaled)
    inertias.append(model.inertia_)

plt.plot(k_values, inertias, marker="o")
plt.grid()
plt.xlabel("Number of clusters k")
plt.ylabel("Inertia")
plt.xticks(list(k_values))
plt.show()
