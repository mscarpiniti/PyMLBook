# -*- coding: utf-8 -*-
"""
This example implements binary logistic regression using gradient descent and a
numerically stable sigmoid function. The model learns a linear decision function
whose output is transformed into a class probability and optimized through the
cross-entropy objective.

Created on Fri Jul 24 15:34:13 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd


class LogisticRegressionGD:
    """Binary logistic regression trained by gradient descent."""

    def __init__(self, eta=0.1, n_iter=500, l2=0.0):
        self.eta = eta
        self.n_iter = n_iter
        self.l2 = l2

    @staticmethod
    def _sigmoid(z):
        z = np.clip(z, -250.0, 250.0)
        return 1.0 / (1.0 + np.exp(-z))

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        n_samples, n_features = X.shape
        self.w_ = np.zeros(n_features)
        self.b_ = 0.0
        self.loss_ = []

        for _ in range(self.n_iter):
            probability = self._sigmoid(X @ self.w_ + self.b_)
            error = probability - y

            grad_w = (X.T @ error) / n_samples + self.l2 * self.w_
            grad_b = error.mean()
            self.w_ -= self.eta * grad_w
            self.b_ -= self.eta * grad_b

            probability = self._sigmoid(X @ self.w_ + self.b_)
            probability = np.clip(probability, 1e-12, 1.0 - 1e-12)
            data_loss = -np.mean(
                y * np.log(probability)
                + (1.0 - y) * np.log(1.0 - probability)
            )
            self.loss_.append(
                data_loss + 0.5 * self.l2 * np.dot(self.w_, self.w_)
            )

        return self

    def decision_function(self, X):
        X = np.asarray(X, dtype=float)
        return X @ self.w_ + self.b_

    def predict_proba(self, X):
        p1 = self._sigmoid(self.decision_function(X))
        return np.column_stack((1.0 - p1, p1))

    def predict(self, X):
        return (self.decision_function(X) >= 0.0).astype(int)




# Apply Logistic Regression to the (binarized) Digit dataset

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


# Plot 9 random images
rng = np.random.default_rng(42)
indices = rng.choice(len(X_train), size=9, replace=False)
fig, axes = plt.subplots(3, 3)

for ax, k in zip(axes.ravel(), indices):
    ax.imshow(X_train[k].reshape(8, 8), cmap="binary")
    ax.set_title(str(y_train[k]))
    ax.axis("off")

fig.tight_layout()


# Standardize the dataset
mean = X_train.mean(axis=0)
std = X_train.std(axis=0)
std[std == 0.0] = 1.0

X_train_std = (X_train - mean) / std
X_test_std = (X_test - mean) / std

# Use the Logistic Regression
lr = LogisticRegressionGD(eta=0.1, n_iter=500, l2=1e-3)
lr.fit(X_train_std, y_train_binary)
y_pred = lr.predict(X_test_std)

# Evaluate the accuracy
accuracy = np.mean(y_pred == y_test_binary)
print(f"Final accuracy: {100.0 * accuracy:.2f}%")


# Plot the loss function
plt.figure()
plt.plot(lr.loss_)
plt.grid()
plt.title('Loss function')
plt.xlabel('Iteration')
plt.ylabel('Loss')
