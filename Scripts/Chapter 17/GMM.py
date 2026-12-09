# -*- coding: utf-8 -*-
"""
This example uses Scikit-learn's GaussianMixture class to estimate a multimodal
probability density. In addition to evaluating the fitted density, the example
computes posterior component responsibilities and generates new observations,
illustrating the probabilistic and generative interpretation of a Gaussian
mixture model.

Created on Thu Sep 17 12:51:50 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture


rng = np.random.default_rng(0)

N1, N2 = 5000, 5000
mean1, mean2 = 0.0, 7.0
var1, var2 = 0.8, 0.6
n_bins = 50

x1 = rng.normal(mean1, np.sqrt(var1), size=N1)
x2 = rng.normal(mean2, np.sqrt(var2), size=N2)
x = np.concatenate((x1, x2))
rng.shuffle(x)

x_grid = np.linspace(x.min() - 2, x.max() + 2, 1000)


X = x.reshape(-1, 1)
x_grid_2d = x_grid.reshape(-1, 1)

gmm = GaussianMixture(
    n_components=2,
    covariance_type='full',
    n_init=10,
    reg_covar=1e-6,
    random_state=0
)
gmm.fit(X)

log_density = gmm.score_samples(x_grid_2d)
pdf = np.exp(log_density)
responsibilities = gmm.predict_proba(X)

generated_samples, component_ids = gmm.sample(1000)


plt.figure()
plt.plot(x_grid, pdf, lw=2)
plt.grid()
plt.title('GMM estimation')
plt.xlabel('x')
plt.ylabel('f(x)')


# %% Select the best number of components with information criteria

"""
This example investigates how the complexity of a Gaussian Mixture Model can be
selected when the number of components is unknown.
Models containing different numbers of Gaussian components are compared using
the Akaike and Bayesian information criteria, illustrating the trade-off between
goodness of fit and model complexity.
"""

results = []

for n_components in range(1, 7):
    model = GaussianMixture(
        n_components=n_components,
        n_init=10,
        reg_covar=1e-6,
        random_state=0
    )
    model.fit(X)
    results.append({
        'components': n_components,
        'AIC': model.aic(X),
        'BIC': model.bic(X)
    })

best_result = min(results, key=lambda item: item['BIC'])
print(best_result)
