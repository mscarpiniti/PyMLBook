# -*- coding: utf-8 -*-
"""
This example implements the Basic Sequential Algorithmic Scheme from scratch.
Observations are processed one at a time and are either assigned to the nearest
existing cluster or used to create a new cluster according to a distance threshold,
illustrating a simple sequential clustering strategy that does not require the
final number of clusters to be specified in advance.
In addition, this example studies the sensitivity of BSAS to its distance threshold.
The clustering procedure is repeated over a range of threshold values and the
resulting number of clusters is monitored, illustrating both the scale dependence
and the order sensitivity of sequential clustering.

Created on Sun Sep 20 17:38:49 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
from sklearn.datasets import make_blobs
import matplotlib.pyplot as plt


class BSAS:
    """Basic Sequential Algorithmic Scheme with centroid updates."""

    def __init__(self, theta=1.0, max_clusters=10):
        self.theta = float(theta)
        self.max_clusters = int(max_clusters)

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)

        centroids = [X[0].copy()]
        sizes = [1]
        labels = np.zeros(X.shape[0], dtype=int)

        for i, x in enumerate(X[1:], start=1):
            distances = np.linalg.norm(np.vstack(centroids) - x, axis=1)
            nearest = int(np.argmin(distances))

            if (
                distances[nearest] > self.theta
                and len(centroids) < self.max_clusters
            ):
                centroids.append(x.copy())
                sizes.append(1)
                labels[i] = len(centroids) - 1
            else:
                labels[i] = nearest
                sizes[nearest] += 1
                centroids[nearest] += (
                    x - centroids[nearest]
                ) / sizes[nearest]

        self.cluster_centers_ = np.vstack(centroids)
        self.labels_ = labels
        self.cluster_sizes_ = np.asarray(sizes)
        self.n_clusters_ = len(centroids)
        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        distances = np.linalg.norm(
            X[:, None, :] - self.cluster_centers_[None, :, :],
            axis=2,
        )
        return np.argmin(distances, axis=1)

    def fit_predict(self, X, y=None):
        return self.fit(X, y).labels_




fixed_centers = [(0, 0), (20, 20)]

X_blobs, y_blobs = make_blobs(
    n_samples=500,
    n_features=2,
    centers=fixed_centers,
    center_box=(-5,25),
    cluster_std=0.5,
    random_state=0,
)

X, y = make_blobs(n_samples=500, n_features=2, centers=fixed_centers, cluster_std=0.5, center_box=(-5,25), shuffle=True, random_state=0)

plt.figure()
plt.scatter(X_blobs[:, 0], X_blobs[:, 1], c='white', edgecolors='black', s=50)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("K-means clustering")
plt.show()



thresholds = np.linspace(0.1, 5.0, 100)
n_clusters = []

for theta in thresholds:
    model = BSAS(theta=theta, max_clusters=40)
    model.fit(X_blobs)
    n_clusters.append(model.n_clusters_)


plt.figure()
plt.plot(thresholds, n_clusters)
plt.xlabel(r"Threshold $\theta$")
plt.ylabel("Number of clusters")
plt.grid()
plt.show()
