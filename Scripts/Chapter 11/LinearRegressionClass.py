# -*- coding: utf-8 -*-
"""
This example implements linear regression using batch gradient descent.
The model parameters are iteratively updated to minimize the mean squared error,
illustrating how an optimization-based learning procedure can recover the same
type of linear predictor obtained through the closed-form least-squares solution.

Created on Fri Jul 24 15:14:42 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt


class LinearRegression:
    """Linear regression trained by batch gradient descent."""

    def __init__(self, eta=0.01, n_iter=200):
        self.eta = eta
        self.n_iter = n_iter

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        self.w_ = np.zeros(X.shape[1])
        self.b_ = 0.0
        self.loss_ = []
        n_samples = X.shape[0]

        for _ in range(self.n_iter):
            prediction = self.predict(X)
            error = y - prediction

            self.w_ += self.eta * (X.T @ error) / n_samples
            self.b_ += self.eta * error.mean()
            self.loss_.append(0.5 * np.mean(error**2))

        return self

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.w_ + self.b_



# Simple toy experiment

N = 50
rng = np.random.default_rng(42)

x_train = 10.0 * rng.random(N)
y_train = 2.0 * x_train - 1.0 + rng.standard_normal(N)
X_train = x_train[:, np.newaxis]

x_test = np.linspace(-1.0, 11.0, 100)
X_test = x_test[:, np.newaxis]


# Use the Linear Regression class
lr = LinearRegression(eta=0.02, n_iter=500)
lr.fit(X_train, y_train)
y_pred = lr.predict(X_test)


# Plot original and predicted data
plt.figure()
plt.scatter(x_train, y_train, label='True')
plt.plot(x_test, y_pred, color='red', label='Predicted')
plt.grid()
plt.title('Linear Regression')
plt.xlabel('Sample')
plt.ylabel('Value')
plt.legend()
