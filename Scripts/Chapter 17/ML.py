# -*- coding: utf-8 -*-
"""
This example illustrates parametric density estimation under the assumption that
the observations follow a Gaussian distribution.
The mean and variance are estimated from the samples using maximum likelihood,
and the resulting fitted Gaussian density is compared with the empirical
distribution of the observations.

Created on Thu Sep 17 12:46:59 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import norm


rng = np.random.default_rng(1)
x_gaussian = rng.normal(loc=2.0, scale=1.5, size=1000)

mean_hat = np.mean(x_gaussian)
variance_hat = np.var(x_gaussian, ddof=0)

grid = np.linspace(
    x_gaussian.min() - 1,
    x_gaussian.max() + 1,
    500
)
pdf_hat = norm.pdf(grid, loc=mean_hat, scale=np.sqrt(variance_hat))

plt.figure()
plt.plot(grid, pdf_hat, lw=2)
plt.grid()
plt.title('ML estimation')
plt.xlabel('x')
plt.ylabel('f(x)')
