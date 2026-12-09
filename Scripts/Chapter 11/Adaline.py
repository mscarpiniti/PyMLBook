# -*- coding: utf-8 -*-
"""
This example implements the Adaptive Linear Neuron using batch gradient descent.
Unlike the perceptron, the learning error is computed from the continuous linear
activation before thresholding, illustrating the connection between linear
classification and squared-error optimization.

Created on Fri Jul 24 15:40:17 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class Adaline:
    """Adaptive linear neuron trained by batch gradient descent."""

    def __init__(self, eta=0.01, n_iter=100):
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
            output = self.decision_function(X)
            error = y - output
            self.w_ += self.eta * (X.T @ error) / n_samples
            self.b_ += self.eta * error.mean()
            self.loss_.append(0.5 * np.mean(error**2))

        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.w_ + self.b_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0.0, 1, -1)





# Apply Adaline to the (binarized) Digit dataset
"""
This example applies the custom Adaline classifier to the standardized binary
digit dataset. The experiment illustrates how a linear neuron trained by
minimizing squared error can be used as a binary classifier after thresholding
its continuous output.
"""

# Load the dataset
data_train = pd.read_csv("../data/optdigits.tra", header=None)
X_train = data_train.iloc[:, :64].to_numpy(dtype=float)
y_train = data_train.iloc[:, 64].to_numpy(dtype=int)

data_test = pd.read_csv("../data/optdigits.tes", header=None)
X_test = data_test.iloc[:, :64].to_numpy(dtype=float)
y_test = data_test.iloc[:, 64].to_numpy(dtype=int)

# Binarize the dataset
y_train_binary = np.where(y_train < 5, 0, 1)
y_test_binary = np.where(y_test < 5, 0, 1)

# Convert labels to -1 and +1
y_train_pm = np.where(y_train_binary == 0, -1, 1)
y_test_pm = np.where(y_test_binary == 0, -1, 1)

# Standardize the dataset
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0.0] = 1.0

X_train_std = (X_train - mean) / std
X_test_std = (X_test - mean) / std

# Use the Adaline
ada = Adaline(eta=0.01, n_iter=300)
ada.fit(X_train_std, y_train_pm)
y_pred = ada.predict(X_test_std)

# Evaluate the accuracy
accuracy = np.mean(y_pred == y_test_pm)
print(f"Final accuracy: {100.0 * accuracy:.2f}%")


# Plot the loss function
plt.figure()
plt.plot(ada.loss_)
plt.grid()
plt.title('Loss function')
plt.xlabel('Iteration')
plt.ylabel('Loss')
