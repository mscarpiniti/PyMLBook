# -*- coding: utf-8 -*-
"""
This example implements a linear soft-margin Support Vector Machine using
mini-batch subgradient descent. The learning procedure combines margin
maximization with regularization and updates the model differently depending on
whether each training observation satisfies or violates the margin constraint.

Created on Fri Jul 24 16:10:09 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


class LinearSVM:
    """Linear soft-margin SVM trained by mini-batch subgradient descent."""

    def __init__(self, eta=0.01, epochs=100, batch_size=32,
                 l2=0.01, shuffle=True, random_state=42):
        self.eta = eta
        self.epochs = epochs
        self.batch_size = batch_size
        self.l2 = l2
        self.shuffle = shuffle
        self.random_state = random_state

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        rng = np.random.default_rng(self.random_state)
        n_samples, n_features = X.shape
        self.w_ = np.zeros(n_features)
        self.b_ = 0.0
        self.loss_ = []

        for _ in range(self.epochs):
            indices = np.arange(n_samples)
            if self.shuffle:
                rng.shuffle(indices)

            for start in range(0, n_samples, self.batch_size):
                batch = indices[start:start + self.batch_size]
                Xb, yb = X[batch], y[batch]
                batch_size = len(batch)

                scores = Xb @ self.w_ + self.b_
                active = yb * scores < 1.0

                grad_w = self.l2 * self.w_
                grad_b = 0.0
                if np.any(active):
                    grad_w -= (Xb[active].T @ yb[active]) / batch_size
                    grad_b -= yb[active].sum() / batch_size

                self.w_ -= self.eta * grad_w
                self.b_ -= self.eta * grad_b

            margins = y * (X @ self.w_ + self.b_)
            hinge = np.maximum(0.0, 1.0 - margins).mean()
            regularizer = 0.5 * self.l2 * np.dot(self.w_, self.w_)
            self.loss_.append(regularizer + hinge)

        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.w_ + self.b_

    def predict(self, X):
        return np.where(self.decision_function(X) >= 0.0, 1, -1)





# Apply LinearSVM to the (binarized) Digit dataset
"""
This example applies the custom linear SVM to a binary handwritten-digit
classification problem. The classifier is trained from scratch while Scikit-learn
is used only for loading and splitting the data, emphasizing the distinction
between the learning algorithm itself and supporting dataset utilities.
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
svm = LinearSVM(eta=0.01, epochs=50, batch_size=32)
svm.fit(X_train_std, y_train_pm)
y_pred = svm.predict(X_test_std)

# Evaluate the accuracy
accuracy = np.mean(y_pred == y_test_pm)
print(f"Final accuracy: {100.0 * accuracy:.2f}%")


# Plot the loss function
plt.figure()
plt.plot(svm.loss_)
plt.grid()
plt.title('Loss function')
plt.xlabel('Iteration')
plt.ylabel('Loss')
