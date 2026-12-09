# -*- coding: utf-8 -*-
"""
This example performs probabilistic clustering using a Gaussian Mixture Model.
Each cluster is represented by a Gaussian component, allowing the method to model
groups with different covariance structures and to provide both hard cluster
assignments and posterior membership probabilities for each observation.

Created on Sun Sep 20 18:05:31 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import make_blobs
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt


X_gmm, _ = make_blobs(
    n_samples=600,
    centers=3,
    cluster_std=[0.5, 1.0, 0.7],
    random_state=0,
)
X_gmm = StandardScaler().fit_transform(X_gmm)

gmm = GaussianMixture(
    n_components=3,
    covariance_type="full",
    n_init=5,
    random_state=0,
)
labels_gmm = gmm.fit_predict(X_gmm)
probabilities = gmm.predict_proba(X_gmm)

X_scaled = StandardScaler().fit_transform(X_gmm)


plt.figure()
plt.scatter(X_scaled[labels_gmm == 0, 0], X_scaled[labels_gmm == 0, 1], s=50, marker='o', edgecolor='black', label='Cluster 1')
plt.scatter(X_scaled[labels_gmm == 1, 0], X_scaled[labels_gmm == 1, 1], s=50, marker='o', edgecolor='black', label='Cluster 2')
plt.scatter(X_scaled[labels_gmm == 2, 0], X_scaled[labels_gmm == 2, 1], s=50, marker='o', edgecolor='black', label='Cluster 3')
plt.legend(scatterpoints=1)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("GMM clustering")
plt.show()
