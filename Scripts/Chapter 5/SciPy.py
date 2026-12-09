# -*- coding: utf-8 -*-
"""
This script show the basic usage of the SciPy library. SciPy is a collection of 
mathematical algorithms and convenience functions built on the NumPy extension 
of Python.
Specifically, the script provides an example of unconstrained and constraned 
optimization; an example of spectral analysis for frequency identification, and
a smoothing filter for removing the effect of noise.

Created on Mon April  27 16:23:55 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# %% Optimization

# SciPy sub-packages must be imported explicitly:
from scipy import optimize as opt
import numpy as np

# A central function in this module is minimize.

# As an example of unconstrained optimization, we find the minimum of the function:
#
# f(x) = - e^{-(x - 0.7)^2},
#
# starting from the initial guess x_0 = 0. We have simply:
def f(x):
    return -np.exp(-(x - 0.7)**2)

x0 = 0.0
sol = opt.minimize(f, x0)
print(sol)


# As an example of constrained optimization, we find the minimum of the function:
#
# f(x_1, x_2) = \sqrt{(x_1 - 3)^2 + (x_2 - 2)^2},
#  s.t.  |x_1| + |x_2| <= 1.5,
#
# starting from the initial guess x_0 = [ 0, 0]. We have simply:

def f(x):
    return np.sqrt((x[0] - 3)**2 + (x[1] - 2)**2)

def cnst(x):
    return np.atleast_1d(1.5 - np.sum(np.abs(x)))

x0 = np.array([0, 0])
sol = opt.minimize(f, x0, constraints={"fun": cnst, "type": "ineq"})
print(sol)



# %% Signal Processing: sectral analysis

# SciPy sub-packages for Fourier transform and signal processing are imported as:
from scipy import fft
from scipy import signal

# As an example, we evaluate the FFT of a signal composed of a sum of two sinusoids
# and a Gaussian noise:
def signal_samples(t, f1, f2):  # For signal generation
    return (2 * np.sin(2 * np.pi * f1 * t) + 3 * np.sin(2 * np.pi * f2 * t) + 2 * np.random.randn(*np.shape(t)))

Fs = 60; T = 4    # Set Fs and time interval
N = Fs*T          # Number of samples
f1 = 5; f2 = 22   # Choose f1 and f2

t = np.linspace(0, T, N)       # Generate sampled t-axes
x = signal_samples(t, f1, f2)  # Generate the signal

X = fft.fft(x)    # Evaluate the FFT

f = fft.fftfreq(N, 1.0/Fs)  # Generate the f-axis
mask = np.where(f >= 0)     # Mask for positive frequencies


import matplotlib.pyplot as plt

fig, ax = plt.subplots(2, 1, figsize=(12, 10))
# Plot of the time-domain signal
ax[0].plot(t, x, label="Time")
ax[0].grid()
ax[0].set_title("Time domain signal")
ax[0].set_xlabel("$t$", fontsize=14)
ax[0].set_ylabel("$x(t)$", fontsize=14)
ax[0].legend()

# Plot of the frequency-domain Amplitude spectrum
ax[1].plot(f[mask], abs(X[mask])/N, label="Amplitude")
ax[1].grid()
ax[1].set_title("Frequency domain signal")
ax[1].set_xlabel("$f$", fontsize=14)
ax[1].set_ylabel("$|X(f)|/N$", fontsize=14)
ax[1].legend()



# %% Signal Processing: filtering

# As a simple example, we generate a noisy signal, composed of the sum of two
# sinusoids and a Gaussian noise.

# Function for signal generation
def signal_samples(t, f1, f2):
    return (2 * np.sin(2 * np.pi * f1 * t) + 3 * np.sin(2 * np.pi * f2 * t) + 0.5 * np.random.randn(*np.shape(t)))

# Settings
Fs = 60; T = 1
N = Fs*T
f1 = 5; f2 = 8

# Generate the noisy signal
t = np.linspace(0, T, N)
x = signal_samples(t, f1, f2)

# We then smooth such a signal with a simple low-pass filter (with impulse
# response equal to h = [1, 1, 1, ...]/M):

# Create the impulse response of a LP filter
M = 4
h = np.ones((M,))/M
y = signal.lfilter(h, 1, x)  # Filter the signal

# Plotting the original and smoothed signals
plt.figure()
plt.plot(t, x, label='Original')
plt.plot(t, y, color='red', label='Smoothed')
plt.grid()
plt.title('Smoothing of a signal')
plt.xlabel('t')
plt.ylabel('Amplitude')
plt.legend()
