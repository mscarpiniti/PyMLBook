# -*- coding: utf-8 -*-
"""
This example illustrates one of the simplest nonparametric approaches to
probability-density estimation.
A normalized histogram is constructed from a set of observations, showing how
the choice of bin width and the available sample size affect the resolution,
variability, and smoothness of the estimated density.
This example generates samples from a bimodal scalar distribution obtained by
combining two Gaussian populations. A normalized histogram is used to estimate
the underlying probability density and is compared with the known theoretical PDF,
illustrating how a histogram can reveal multiple modes in an unknown distribution.

Created on Wed Sep 16 19:17:30 2026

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

plt.figure()
plt.plot(x)
plt.grid()
plt.xlabel('Sample index')
plt.ylabel('Amplitude')
plt.title('Random sequence')

x_grid = np.linspace(x.min() - 2, x.max() + 2, 1000)
true_pdf = (
    (N1 / len(x)) * norm.pdf(x_grid, mean1, np.sqrt(var1))
    + (N2 / len(x)) * norm.pdf(x_grid, mean2, np.sqrt(var2))
)

plt.figure()
plt.hist(x, bins=n_bins, density=True, label='Histogram')
plt.plot(x_grid, true_pdf, 'k', lw=2, label='True PDF')
plt.grid()
plt.title('Histogram estimation')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
