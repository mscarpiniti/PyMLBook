# -*- coding: utf-8 -*-
"""
This example illustrates adaptive system identification using the Least Mean
Squares algorithm. An unknown finite-impulse-response system is excited by a
random input signal, and the adaptive filter updates its coefficients sample by
sample in order to minimize the instantaneous squared prediction error.

The example also studies the convergence behavior of the LMS algorithm through
its mean-square-error learning curve. The identification experiment is repeated
over several independent input and noise realizations, and the squared errors
are averaged to obtain a smoother estimate of the algorithm's expected transient
behavior.

Created on Fri Jul 24 14:35:28 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
from scipy import signal as sp
import matplotlib.pyplot as plt


def lms(x, d, mu, M):
    L = len(x)
    e = np.zeros(L)      # Error signal
    y = np.zeros(L)      # Filter output
    w = np.zeros(M)      # Coefficient vector
    x_vec = np.zeros(M)  # Input delay line

    for n in range(L):
        x_vec[1:] = x_vec[:-1]
        x_vec[0] = x[n]

        y[n] = w @ x_vec
        e[n] = d[n] - y[n]
        w += mu * e[n] * x_vec

    return y, e



#  System identification

N = 10000
N_avg = 30
SNR_dB = 30
w0 = np.array([1.0000, -0.7500, 0.5000, -0.2500, 0.1250])
M = len(w0)
mu = 0.01

e_avg = np.zeros(N)

for k in range(N_avg):
    print(">", end="")

    x = np.random.randn(N)
    r = sp.lfilter(w0, [1.0], x)

    signal_power = np.mean(r**2)
    noise_power = signal_power / (10**(SNR_dB / 10))
    v = np.sqrt(noise_power) * np.random.randn(N)
    d = r + v

    y, e = lms(x, d, mu, M)
    e_avg += e**2

MSE = 10 * np.log10(e_avg / N_avg + np.finfo(float).eps)



plt.figure()
plt.plot(MSE)
plt.grid()
plt.title("MSE learning curve")
plt.xlabel("Sample")
plt.ylabel("MSE [dB]")
