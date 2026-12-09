# -*- coding: utf-8 -*-
"""
This example applies Kernel Density Estimation to obtain a smooth estimate of
the bimodal probability density.
A Gaussian kernel is placed around each observation, and their contributions are
combined to illustrate how the bandwidth controls the trade-off between local
detail and smoothing.

Created on Wed Sep 16 19:26:01 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm
from sklearn.neighbors import KernelDensity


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

X = x.reshape(-1, 1)
x_grid_2d = x_grid.reshape(-1, 1)

kde = KernelDensity(kernel='gaussian', bandwidth=0.5)
kde.fit(X)

log_density = kde.score_samples(x_grid_2d)
pdf = np.exp(log_density)

plt.figure()
plt.plot(x_grid, pdf, lw=2)
plt.grid()
plt.title('Kernel density estimation')
plt.xlabel('x')
plt.ylabel('f(x)')



# %% Bandwith selection

"""
This example investigates the automatic selection of the bandwidth parameter in
Kernel Density Estimation (KDE).
Several candidate bandwidths are compared using cross-validated log-likelihood,
illustrating how a fundamental smoothing parameter can be selected from the data
rather than chosen only by visual inspection.
"""

from sklearn.model_selection import GridSearchCV

bandwidth_grid = np.logspace(-1.2, 0.8, 30)

# A subset keeps the illustrative search reasonably fast.
indices = rng.choice(len(X), size=2000, replace=False)
X_search = X[indices]

search = GridSearchCV(
    KernelDensity(kernel='gaussian'),
    param_grid={'bandwidth': bandwidth_grid},
    cv=5
)
search.fit(X_search)

selected_bandwidth = search.best_params_['bandwidth']
best_kde = KernelDensity(
    kernel='gaussian',
    bandwidth=selected_bandwidth
).fit(X)

print('Selected bandwidth:', selected_bandwidth)
