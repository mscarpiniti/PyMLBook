# -*- coding: utf-8 -*-
"""
This example implements the LMS algorithm as a reusable Python class with
separate methods for coefficient adaptation and prediction.
The structure emphasizes the distinction between online parameter updates and
the subsequent use of the learned filter, while anticipating the estimator-style
interfaces introduced in later chapters.

Created on Fri Jul 24 14:38:05 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
from scipy import signal as sp
import matplotlib.pyplot as plt


class LMS:

    def __init__(self, M, mu=0.01):
        self.M = M
        self.mu = mu
        self.w_ = np.zeros(M)

    def update(self, x_vec, d):
        y = np.dot(self.w_, x_vec)
        e = d - y

        grad = e * x_vec   # LMS gradient
        self.w_ += self.mu * grad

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



# %% Experiment settings and unknown system

N = 10000
N_avg = 30
SNR_dB = 30
w0 = np.array([1.0000, -0.7500, 0.5000, -0.2500, 0.1250])
M = len(w0)
mu = 0.01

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

    lms = LMS(M, mu=mu)
    x_vec = np.zeros(M)
    e = np.zeros(N)

    for n in range(N):
        x_vec[1:] = x_vec[:-1]
        x_vec[0] = x[n]
        e[n] = lms.update(x_vec, d[n])

    e_avg += e**2

print()
MSE = 10 * np.log10(e_avg / N_avg + np.finfo(float).eps)

# Plot the MSE learning curve
lms.plot_MSE(MSE)

# Print the coefficients estimated in the last trial
print(lms.w_)
