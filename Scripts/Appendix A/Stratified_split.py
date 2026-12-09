# -*- coding: utf-8 -*-
"""
This example implements a stratified train--test split using only NumPy.
Observations from each class are divided separately so that the resulting
training and test subsets approximately preserve the original class proportions.

Created on Sun Sep 20 18:36:30 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import seaborn as sns


def stratified_split(X, y, test_fraction=0.2, seed=None):
    """Return stratified train and test subsets."""
    X = np.asarray(X)
    y = np.asarray(y)

    rng = np.random.default_rng(seed)
    train_indices = []
    test_indices = []

    for label in np.unique(y):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)

        n_test = max(1, int(round(test_fraction * len(indices))))
        if n_test >= len(indices):
            n_test = len(indices) - 1

        test_indices.extend(indices[:n_test])
        train_indices.extend(indices[n_test:])

    train_indices = np.asarray(train_indices)
    test_indices = np.asarray(test_indices)
    rng.shuffle(train_indices)
    rng.shuffle(test_indices)

    return X[train_indices], X[test_indices], y[train_indices], y[test_indices]




dataset = sns.load_dataset('penguins')

X = dataset[["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]]
y = dataset["species"]

print("Dataset size:", X.shape[0])


mapping = {'Adelie': 0, 'Chinstrap': 1, 'Gentoo': 2}
y = y.map(mapping)


X_train, X_test, y_train, y_test = stratified_split(X, y, test_fraction=0.33)

print("Training set size:", X_train.shape[0])
print("Test set size:", X_test.shape[0])


# Check for dataset proportion between classes
print("Dataset:", np.bincount(y)/len(y))
print("Training set:", np.bincount(y_train)/len(y_train))
print("Test set:", np.bincount(y_test)/len(y_test))
