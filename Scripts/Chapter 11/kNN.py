# -*- coding: utf-8 -*-
"""
This example implements a (k)-nearest-neighbor classifier from scratch.
Predictions are obtained from the labels of the closest training observations
using either uniform or distance-weighted voting, illustrating an instance-based
learning method that requires no explicit parametric training phase.

Created on Fri Jul 24 15:22:33 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
# import matplotlib.pyplot as plt
from seaborn import load_dataset



class KNNClassifier:
    """A simple k-nearest-neighbors classifier."""

    def __init__(self, n_neighbors=5, weights="uniform"):
        self.n_neighbors = int(n_neighbors)
        self.weights = weights

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)

        self.X_train_ = X.copy()
        self.y_train_ = y.copy()
        return self

    def _vote(self, labels, distances):
        # An exact match should dominate all nonzero-distance neighbors.
        exact = distances == 0.0
        if np.any(exact):
            labels = labels[exact]
            vote_weights = np.ones(labels.shape[0])
        elif self.weights == "distance":
            vote_weights = 1.0 / distances
        else:
            vote_weights = np.ones(labels.shape[0])

        classes, inverse = np.unique(labels, return_inverse=True)
        scores = np.bincount(inverse, weights=vote_weights)
        return classes[np.argmax(scores)]

    def predict(self, X):
        X = np.asarray(X, dtype=float)

        predictions = []
        k = self.n_neighbors

        for x in X:
            distances = np.linalg.norm(self.X_train_ - x, axis=1)
            indices = np.argpartition(distances, k - 1)[:k]
            predictions.append(
                self._vote(self.y_train_[indices], distances[indices])
            )

        return np.asarray(predictions)



# %% Apply kNN to the Penguin dataset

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


model = KNNClassifier(n_neighbors=7, weights="distance")
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

accuracy = np.mean(y_pred == y_test)
print(f"Accuracy = {100.0 * accuracy:.2f}%")
