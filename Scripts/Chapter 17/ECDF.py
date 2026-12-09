# -*- coding: utf-8 -*-
"""
This example illustrates how the empirical cumulative distribution function can
be converted into a smooth approximation by replacing its discontinuous step
functions with sigmoid functions.
Differentiating the resulting smoothed CDF provides a continuous probability-density
estimate and establishes a direct connection between empirical-distribution
smoothing and kernel density estimation.

Created on Wed Sep 16 19:40:32 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import expit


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



def smooth_ecdf_density(samples, x_grid, beta=4.0):
    samples = np.asarray(samples, dtype=float).ravel()
    x_grid = np.asarray(x_grid, dtype=float).ravel()
    u = beta * (x_grid[:, None] - samples[None, :])
    sigmoid = expit(u) # The logistic function
    cdf = np.mean(sigmoid, axis=1)
    pdf = beta * np.mean(sigmoid * (1.0 - sigmoid), axis=1)

    return cdf, pdf



_, pdf = smooth_ecdf_density(x, x_grid, beta=5)


plt.figure()
plt.plot(x_grid, pdf, lw=2)
plt.grid()
plt.title('ECDF estimation')
plt.xlabel('x')
plt.ylabel('f(x)')
