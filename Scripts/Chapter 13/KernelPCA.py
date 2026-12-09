# -*- coding: utf-8 -*-
"""
This example illustrates nonlinear dimensionality reduction using Kernel PCA on
a two-moons dataset.
An RBF kernel implicitly maps the observations into a nonlinear feature space,
allowing structures that cannot be separated by ordinary linear PCA to be
represented more effectively.

Created on Wed Jul 29 17:27:44 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import matplotlib.pyplot as plt


# %% Application on Moons dataset

from sklearn.decomposition import PCA, KernelPCA
from sklearn.datasets import make_moons

X, y = make_moons(n_samples=500, noise=0.0, random_state=42)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)    # Evaluating PCA

kpca = KernelPCA(n_components=2, kernel='rbf', gamma=15)
X_kpca = kpca.fit_transform(X)  # Evaluating KPCA


plt.figure()
plt.subplot(1,3,1)
plt.scatter(X[:,0], X[:,1], c=y)
plt.title("Original Moons dataset")
plt.xlabel("x1")
plt.ylabel("x2")

plt.subplot(1,3,2)
plt.scatter(X_pca[:,0], X_pca[:,1], c=y)
plt.title("Projected Moons dataset with PCA")
plt.xlabel("PC1")
plt.ylabel("PC2")

plt.subplot(1,3,3)
plt.scatter(X_kpca[:,0], X_kpca[:,1], c=y)
plt.title("Projected Moons dataset with KPCA")
plt.xlabel("PC1")
plt.ylabel("PC2")




# %% Application on Circles dataset

from sklearn.decomposition import PCA, KernelPCA
from sklearn.datasets import make_circles

X, y = make_circles(n_samples=500, factor=0.3, noise=0.05, random_state=42)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)    # Evaluating PCA

kpca = KernelPCA(n_components=2, kernel='rbf', gamma=10)
X_kpca = kpca.fit_transform(X)  # Evaluating KPCA


plt.figure()
plt.subplot(1,3,1)
plt.scatter(X[:,0], X[:,1], c=y)
plt.title("Original Circles dataset")
plt.xlabel("x1")
plt.ylabel("x2")

plt.subplot(1,3,2)
plt.scatter(X_pca[:,0], X_pca[:,1], c=y)
plt.title("Projected Circles dataset with PCA")
plt.xlabel("PC1")
plt.ylabel("PC2")

plt.subplot(1,3,3)
plt.scatter(X_kpca[:,0], X_kpca[:,1], c=y)
plt.title("Projected Circles dataset with KPCA")
plt.xlabel("PC1")
plt.ylabel("PC2")
