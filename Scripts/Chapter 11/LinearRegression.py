# -*- coding: utf-8 -*-
"""
This example implements linear regression from scratch using the least-squares
solution. The regression parameters are obtained numerically without explicitly
inverting the normal-equation matrix, illustrating a stable way to estimate the
affine relationship between input features and a continuous target.

Created on Fri Jul 24 15:00:45 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt


def linear_regression_ls(X, y):
    """Return the least-squares parameters [bias, coefficients]."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    X_aug = np.column_stack((np.ones(X.shape[0]), X))
    w, _, _, _ = np.linalg.lstsq(X_aug, y, rcond=None)
    # w = np.dot(np.dot(np.linalg.inv(np.dot(X_aug.T, X_aug)), X_aug.T), y)
    return w


# Simple toy experiment

N = 50
rng = np.random.default_rng(42)

x_train = 10.0 * rng.random(N)
y_train = 2.0 * x_train - 1.0 + rng.standard_normal(N)
X_train = x_train[:, np.newaxis]


# Estimate weights
w = linear_regression_ls(X_train, y_train)
print(w)


# Predict new data
x_test = np.linspace(-1.0, 11.0, 100)
X_test = x_test[:, np.newaxis]

y_pred = w[0] + w[1] * x_test


# Plot original and predicted data
plt.figure()
plt.scatter(x_train, y_train, label='True')
plt.plot(x_test, y_pred, color='red', label='Predicted')
plt.grid()
plt.title('Linear Regression')
plt.xlabel('Sample')
plt.ylabel('Value')
plt.legend()
