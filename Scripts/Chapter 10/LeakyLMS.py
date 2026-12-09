# -*- coding: utf-8 -*-
"""
This example implements the Leaky LMS algorithm by adding an (\ell_2)-type
shrinkage term to the conventional LMS update.
The leakage continuously pulls the adaptive coefficients toward zero, helping to
limit coefficient drift while introducing a controlled bias in the estimated
system.

Created on Fri Jul 24 14:48:27 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
from scipy import signal as sp
import matplotlib.pyplot as plt


class LeakyLMS:

    def __init__(self, M, mu=0.01, alpha=0.001):
        self.M = M
        self.mu = mu
        self.alpha = alpha
        self.w_ = np.zeros(M)

    def update(self, x_vec, d):
        y = np.dot(self.w_, x_vec)
        e = d - y

        self.w_ = ((1 - self.mu * self.alpha) * self.w_
                   + self.mu * e * x_vec)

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
mu = 0.01
alpha = 0.01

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

    leaky_lms = LeakyLMS(M, mu=mu, alpha=alpha)
    x_vec = np.zeros(M)
    e = np.zeros(N)

    for n in range(N):
        x_vec[1:] = x_vec[:-1]
        x_vec[0] = x[n]
        e[n] = leaky_lms.update(x_vec, d[n])

    e_avg += e**2

print()
MSE = 10 * np.log10(e_avg / N_avg + np.finfo(float).eps)

# Plot the MSE learning curve
leaky_lms.plot_MSE(MSE)

# Print the coefficients estimated in the last trial
print(leaky_lms.w_)
