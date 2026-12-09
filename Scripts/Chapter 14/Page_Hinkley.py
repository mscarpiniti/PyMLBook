# -*- coding: utf-8 -*-
"""
This example shows an alternative sequential change-detection method: the Page–Hinkley
test.

Created on Sun Sep 20 19:58:19 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt


def page_hinkley(z, delta=0.01, threshold=10.0):
    mean = 0.0
    cumulative = 0.0
    minimum = 0.0

    for n, value in enumerate(z, start=1):

        # Running mean
        mean += (value - mean) / n

        # Cumulative deviation
        cumulative += value - mean - delta

        # Historical minimum
        minimum = min(minimum, cumulative)

        # Change detection
        if cumulative - minimum > threshold:
            return n - 1

    return None



# Generate a sequence with a change in the mean
rng = np.random.default_rng(1)

N = 1000
change_point = 500

z = rng.normal(0.0, 0.5, N)
z[change_point:] += 1.0


detected_change = page_hinkley(z, threshold=20)


if detected_change is not None:
    print("Actual change:", change_point)
    print("Detected change:", detected_change)

    # Plot monitored data
    plt.figure()
    plt.plot(z)
    plt.axvline(change_point, linestyle='--', label='Actual change')
    plt.axvline(detected_change, linestyle=':', label='Detected change')
    plt.xlabel('Sample')
    plt.ylabel('Monitored statistic')
    plt.legend()
    plt.show()
else:
    print("No change detection detected")
