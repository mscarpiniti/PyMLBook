# -*- coding: utf-8 -*-
"""
This example implements the classical binary perceptron learning algorithm from
scratch. Model parameters are updated only when an observation is misclassified,
illustrating a simple mistake-driven learning rule for constructing a linear
decision boundary.

Created on Fri Jul 24 15:43:20 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class Perceptron:
    """Binary perceptron for labels -1 and +1."""

    def __init__(self, eta=0.01, n_iter=50, shuffle=True,
                 random_state=1):
        self.eta = eta
        self.n_iter = n_iter
        self.shuffle = shuffle
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        rng = np.random.default_rng(self.random_state)
        self.w_ = np.zeros(X.shape[1])
        self.b_ = 0.0
        self.errors_ = []

        for _ in range(self.n_iter):
            indices = np.arange(X.shape[0])
            if self.shuffle:
                rng.shuffle(indices)

            errors = 0
            for i in indices:
                prediction = self.predict(X[i:i + 1])[0]
                update = self.eta * (y[i] - prediction)
                if update != 0.0:
                    self.w_ += update * X[i]
                    self.b_ += update
                    errors += 1
            self.errors_.append(errors)

        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.w_ + self.b_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0.0, 1, -1)




# Apply Perceptron to the (binarized) Digit dataset
"""
This example applies the custom perceptron to the binary digit-classification
task. The binary labels are converted from ({0,1}) to ({-1,+1}), and the learned
linear classifier is evaluated on previously unseen digit observations.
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

# Use the Perceptron
pct = Perceptron(eta=0.01, n_iter=100, random_state=42)
pct.fit(X_train_std, y_train_pm)
y_pred = pct.predict(X_test_std)

# Evaluate the accuracy
accuracy = np.mean(y_pred == y_test_pm)
print(f"Final accuracy: {100.0 * accuracy:.2f}%")


# Plot the errors
plt.figure()
plt.plot(pct.errors_)
plt.grid()
plt.title('Loss function')
plt.xlabel('Iteration')
plt.ylabel('Loss')
