# -*- coding: utf-8 -*-
"""
This example implements the Recursive Least Squares algorithm for adaptive
system identification.
RLS minimizes an exponentially weighted least-squares criterion and recursively
updates both the coefficient vector and an inverse correlation matrix, providing
much faster convergence than gradient-based algorithms at the cost of higher
computational and memory requirements.

Created on Fri Jul 24 14:53:44 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
from scipy import signal as sp
import matplotlib.pyplot as plt


class RLS:

    def __init__(self, M, lam=0.99, delta=1.0):
        self.M = M
        self.lam = lam
        self.delta = delta

        self.w_ = np.zeros(M)
        self.P_ = (1.0 / delta) * np.eye(M)

    def update(self, x_vec, d):
        x_vec = np.asarray(x_vec).reshape(-1)

        # A priori output and error
        y = self.w_ @ x_vec
        e = d - y

        # Gain vector
        Px = self.P_ @ x_vec
        denominator = self.lam + x_vec @ Px
        k = Px / denominator

        # Coefficient and inverse-correlation updates
        self.w_ += k * e
        self.P_ = (self.P_ - np.outer(k, Px)) / self.lam

        return e

    def predict(self, x):
        y = sp.lfilter(self.w_, [1.0], x)

        return y

    def plot_MSE(self, MSE):
        plt.figure()
        plt.plot(MSE)
        plt.grid()
        plt.title("MSE learning curve")
        plt.xlabel("Sample")
        plt.ylabel("MSE [dB]")




# Experiment settings and unknown system

N = 10000
N_avg = 30
SNR_dB = 30
w0 = np.array([1.0000, -0.7500, 0.5000, -0.2500, 0.1250])
M = len(w0)
lam = 0.999

# Average the squared error over independent trials
e_avg = np.zeros(N)

for k in range(N_avg):
    print(">", end="")

    x = np.random.randn(N)
    r = sp.lfilter(w0, [1.0], x)

    signal_power = np.mean(r**2)
    noise_power = signal_power / (10**(SNR_dB / 10))
    v = np.sqrt(noise_power) * np.random.randn(N)
    d = r + v

    rls = RLS(M, lam=lam)
    x_vec = np.zeros(M)
    e = np.zeros(N)

    for n in range(N):
        x_vec[1:] = x_vec[:-1]
        x_vec[0] = x[n]
        e[n] = rls.update(x_vec, d[n])

    e_avg += e**2

print()
MSE = 10 * np.log10(e_avg / N_avg + np.finfo(float).eps)

# Plot the MSE learning curve
rls.plot_MSE(MSE)

# Print the coefficients estimated in the last trial
print(rls.w_)
