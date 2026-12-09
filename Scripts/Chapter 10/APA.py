# -*- coding: utf-8 -*-
"""
This example implements the Affine Projection Algorithm (APA) using several recent
input vectors simultaneously. By projecting the current coefficient estimate
toward the affine subspace defined by multiple data constraints, APA generalizes
NLMS and can provide faster convergence for correlated input signals.

Created on Fri Jul 24 14:50:41 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
from scipy import signal as sp
import matplotlib.pyplot as plt


class APA:

    def __init__(self, M, K=4, mu=0.5, delta=1e-3):
        self.M = M
        self.K = K
        self.mu = mu
        self.delta = delta

        self.w_ = np.zeros(M)
        self.X_ = np.zeros((M, K))
        self.d_ = np.zeros(K)

    def update(self, x_vec, d):
        # Update the input and desired-signal buffers
        self.X_ = np.roll(self.X_, shift=1, axis=1)
        self.X_[:, 0] = x_vec

        self.d_ = np.roll(self.d_, shift=1)
        self.d_[0] = d

        # A priori output and error vectors
        y_vec = self.X_.T @ self.w_
        e_vec = self.d_ - y_vec

        # Solve the regularized projection system
        G = self.X_.T @ self.X_
        G += self.delta * np.eye(self.K)
        correction = np.linalg.solve(G, e_vec)

        self.w_ += self.mu * self.X_ @ correction

        return e_vec[0]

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
K = 4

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

    apa = APA(M, mu=mu, K=K)
    x_vec = np.zeros(M)
    e = np.zeros(N)

    for n in range(N):
        x_vec[1:] = x_vec[:-1]
        x_vec[0] = x[n]
        e[n] = apa.update(x_vec, d[n])

    e_avg += e**2

print()
MSE = 10 * np.log10(e_avg / N_avg + np.finfo(float).eps)

# Plot the MSE learning curve
apa.plot_MSE(MSE)

# Print the coefficients estimated in the last trial
print(apa.w_)
