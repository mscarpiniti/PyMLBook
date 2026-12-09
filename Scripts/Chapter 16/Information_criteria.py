# -*- coding: utf-8 -*-
"""
This example investigates model complexity using polynomial regression on
synthetic noisy data generated from a cubic relationship.
Polynomial models of increasing degree are fitted to the same observations, and
their residual errors are combined with explicit complexity penalties to
compute the Akaike and Bayesian information criteria.
This example compares polynomial regression models using AIC and BIC as
alternative criteria for balancing goodness of fit and model complexity.
By selecting the degree that minimizes each criterion, the experiment illustrates
how information criteria can discourage unnecessarily complex models and provide
a statistical perspective on the underfitting--overfitting trade-off.

Created on Wed Sep 16 18:55:49 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression


# Generate a nonlinear dataset
rng = np.random.default_rng(1)

N = 80
X = np.linspace(-3, 3, N).reshape(-1, 1)
x = X[:, 0]

y = 1.0 + 1.5*x - 0.8*x**2 + 0.35*x**3 + rng.normal(0, 2.0, size=N)


degrees = range(1, 11)
aic_values = []
bic_values = []

for degree in degrees:

    model = make_pipeline(
        PolynomialFeatures(degree=degree, include_bias=False),
        LinearRegression()
    )

    model.fit(X, y)
    y_pred = model.predict(X)

    # Residual sum of squares
    rss = np.sum((y - y_pred)**2)

    # d+1 regression coefficients plus noise variance
    k = degree + 2

    # Constants common to all models are omitted
    aic = N * np.log(rss / N) + 2 * k
    bic = N * np.log(rss / N) + k * np.log(N)

    aic_values.append(aic)
    bic_values.append(bic)


best_aic = degrees[np.argmin(aic_values)]
best_bic = degrees[np.argmin(bic_values)]

print("Best degree according to AIC:", best_aic)
print("Best degree according to BIC:", best_bic)


# Plot the criteria
plt.figure()
plt.plot(degrees, aic_values, 'o-', label='AIC')
plt.plot(degrees, bic_values, 's-', label='BIC')

plt.xlabel('Polynomial degree')
plt.ylabel('Information criterion')
plt.legend()
plt.grid()
plt.show()
