# -*- coding: utf-8 -*-
"""
This example implements a (k)-nearest-neighbor density estimator for both scalar
and multidimensional observations.
The local density is estimated from the distance to the (k)-th nearest sample,
illustrating an adaptive approach in which the effective smoothing region becomes
smaller in dense areas and larger in sparse regions.
This example compares (k)-nearest-neighbor density estimates obtained with
different values of (k). The experiment illustrates the role of (k) as a smoothing
parameter: small values produce a more local but variable estimate, whereas larger
values provide stronger smoothing at the cost of reduced local detail.

Created on Wed Sep 16 19:29:43 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from math import gamma
from sklearn.neighbors import NearestNeighbors
import numpy as np
import matplotlib.pyplot as plt


rng = np.random.default_rng(0)

N1, N2 = 5000, 5000
mean1, mean2 = 0.0, 7.0
var1, var2 = 0.8, 0.6
n_bins = 50

x1 = rng.normal(mean1, np.sqrt(var1), size=N1)
x2 = rng.normal(mean2, np.sqrt(var2), size=N2)
x = np.concatenate((x1, x2))
rng.shuffle(x)

plt.figure()
plt.plot(x)
plt.grid()
plt.xlabel('Sample index')
plt.ylabel('Amplitude')
plt.title('Random sequence')

x_grid = np.linspace(x.min() - 2, x.max() + 2, 1000)


def knn_density(X, X_query, k=10):
    X = np.asarray(X, dtype=float)
    X_query = np.asarray(X_query, dtype=float)

    if X.ndim == 1:
        X = X.reshape(-1, 1)
    if X_query.ndim == 1:
        X_query = X_query.reshape(-1, 1)

    neighbors = NearestNeighbors(n_neighbors=k)
    neighbors.fit(X)
    distances, _ = neighbors.kneighbors(X_query)

    radius = np.maximum(distances[:, -1], np.finfo(float).eps)
    d = X.shape[1]
    unit_ball_volume = np.pi ** (d / 2) / gamma(d / 2 + 1)

    return k / (len(X) * unit_ball_volume * radius ** d)



for k in (10, 50):
    density = knn_density(x, x_grid, k=k)
    plt.figure()
    plt.plot(x_grid, density, label=f'k={k}')
    plt.grid()
    plt.title('knn density estimation')
    plt.xlabel('x')
    plt.ylabel('f(x)')
    plt.legend()
