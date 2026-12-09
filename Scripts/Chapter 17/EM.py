# -*- coding: utf-8 -*-
"""
This example implements the Expectation--Maximization algorithm for fitting a
one-dimensional Gaussian Mixture Model.
The E-step estimates the posterior responsibilities of the mixture components,
while the M-step updates their weights, means, and variances, illustrating how
a multimodal density can be learned when the component assignments are unknown.

Created on Thu Sep 17 12:49:18 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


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


def normal_pdf_1d(x, mean, variance):
    variance = np.maximum(variance, 1e-12)
    return (
        np.exp(-0.5 * (x - mean) ** 2 / variance)
        / np.sqrt(2.0 * np.pi * variance)
    )

def fit_gmm_1d(x, n_components=2, max_iter=200, tol=1e-6, random_state=0):
    x = np.asarray(x, dtype=float).ravel()

    rng = np.random.default_rng(random_state)
    means = rng.choice(x, size=n_components, replace=False)
    variances = np.full(n_components, max(np.var(x), 1e-6))
    weights = np.full(n_components, 1.0 / n_components)

    log_likelihood = []
    tiny = np.finfo(float).tiny

    for _ in range(max_iter):
        component_pdf = np.column_stack([
            normal_pdf_1d(x, means[m], variances[m])
            for m in range(n_components)
        ])

        weighted_pdf = component_pdf * weights
        normalizer = np.maximum(weighted_pdf.sum(axis=1, keepdims=True), tiny)
        responsibilities = weighted_pdf / normalizer

        value = float(np.log(normalizer[:, 0]).sum())
        log_likelihood.append(value)

        effective_size = np.maximum(responsibilities.sum(axis=0), tiny)
        weights = effective_size / len(x)
        means = (responsibilities * x[:, None]).sum(axis=0) / effective_size

        variances = (
            responsibilities * (x[:, None] - means) ** 2
        ).sum(axis=0) / effective_size
        variances = np.maximum(variances, 1e-6)

        if (
            len(log_likelihood) > 1
            and abs(log_likelihood[-1] - log_likelihood[-2])
            <= tol * (1.0 + abs(log_likelihood[-2]))
        ):
            break

    return weights, means, variances, log_likelihood


weights, means, variances, history = fit_gmm_1d(x, n_components=2)

pdf_em = sum(
    weights[m]
    * normal_pdf_1d(x_grid, means[m], variances[m])
    for m in range(len(weights))
)

plt.plot(x_grid, pdf_em, lw=2)
plt.xlabel('x')
plt.ylabel('f(x)')
