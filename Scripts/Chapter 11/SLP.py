# -*- coding: utf-8 -*-
"""
This example implements multiclass logistic regression using the softmax function
and cross-entropy loss. A separate linear score is produced for each class, and
the resulting scores are converted into normalized class probabilities that are
optimized jointly by gradient descent.

Created on Fri Jul 24 15:50:36 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt
from seaborn import load_dataset


class SoftmaxRegression:
    """Multiclass linear classifier with a softmax output."""

    def __init__(self, eta=0.05, n_iter=500, l2=0.0):
        self.eta = eta
        self.n_iter = n_iter
        self.l2 = l2

    @staticmethod
    def _softmax(Z):
        Z = Z - Z.max(axis=1, keepdims=True)
        exp_Z = np.exp(Z)
        return exp_Z / exp_Z.sum(axis=1, keepdims=True)

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_, y_index = np.unique(y, return_inverse=True)

        n_samples, n_features = X.shape
        n_classes = len(self.classes_)
        Y = np.eye(n_classes)[y_index]

        self.W_ = np.zeros((n_features, n_classes))
        self.b_ = np.zeros(n_classes)
        self.loss_ = []

        for _ in range(self.n_iter):
            probabilities = self._softmax(X @ self.W_ + self.b_)
            error = probabilities - Y

            grad_W = (X.T @ error) / n_samples + self.l2 * self.W_
            grad_b = error.mean(axis=0)
            self.W_ -= self.eta * grad_W
            self.b_ -= self.eta * grad_b

            probabilities = self._softmax(X @ self.W_ + self.b_)
            probabilities = np.clip(probabilities, 1e-12, 1.0)
            data_loss = -np.mean(np.sum(Y * np.log(probabilities), axis=1))
            self.loss_.append(
                data_loss + 0.5 * self.l2 * np.sum(self.W_**2)
            )

        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return self._softmax(X @ self.W_ + self.b_)

    def predict(self, X):
        indices = np.argmax(self.predict_proba(X), axis=1)
        return self.classes_[indices]



# Apply SoftmaxRegression to the Penguin dataset

rng = np.random.default_rng(42)
data = load_dataset("penguins")
columns = [
    "species",
    "bill_length_mm",
    "bill_depth_mm",
    "flipper_length_mm",
    "body_mass_g",
]

data = data[columns].dropna()
idx = rng.permutation(len(data))
data = data.iloc[idx].reset_index(drop=True)

X = data.iloc[:, 1:].to_numpy(dtype=float)
label_map = {"Adelie": 0, "Chinstrap": 1, "Gentoo": 2}
y = data["species"].map(label_map).to_numpy(dtype=int)

n_train = int(0.67 * len(data))
X_train, X_test = X[:n_train], X[n_train:]
y_train, y_test = y[:n_train], y[n_train:]


slp = SoftmaxRegression(eta=0.001, n_iter=100_000)
slp.fit(X_train, y_train)
y_pred = slp.predict(X_test)

accuracy = np.mean(y_pred == y_test)
print(f"Accuracy = {100.0 * accuracy:.2f}%")


# Plot the loss function
plt.figure()
plt.plot(slp.loss_)
plt.grid()
plt.title('Loss function')
plt.xlabel('Iteration')
plt.ylabel('Loss')
