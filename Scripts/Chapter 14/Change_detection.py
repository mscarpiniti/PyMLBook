# -*- coding: utf-8 -*-
"""
This examples implements a classical sequential change-detection technique: the
cumulative sum (CUSUM) method.

Created on Sun Sep 20 12:52:56 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt

# Generate a sequence with a change in the mean
rng = np.random.default_rng(1)

N = 1000
change_point = 500

z = rng.normal(0.0, 0.5, N)
z[change_point:] += 1.0

# CUSUM parameters
mu0 = 0.0       # reference mean
nu = 0.25       # tolerance
h = 5.0         # detection threshold

g = np.zeros(N)
detected_change = None

for n in range(1, N):
    g[n] = max(0.0, g[n-1] + z[n] - mu0 - nu)

    if g[n] > h and detected_change is None:
        detected_change = n

print("Actual change:", change_point)
print("Detected change:", detected_change)

# Plot monitored data
plt.figure()
plt.plot(z)
plt.grid()
plt.axvline(change_point, linestyle='--',
            label='Actual change')
plt.axvline(detected_change, linestyle=':',
            label='Detected change')
plt.xlabel('Sample')
plt.ylabel('Monitored statistic')
plt.legend()
plt.show()

# Plot CUSUM statistic
plt.figure()
plt.plot(g)
plt.grid()
plt.axhline(h, linestyle='--',
            label='Threshold')
plt.xlabel('Sample')
plt.ylabel('CUSUM statistic')
plt.legend()
plt.show()
