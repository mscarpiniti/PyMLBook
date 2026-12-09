# -*- coding: utf-8 -*-
"""
This example shows a simple way to split a dataset into three subsets: a
training, validation, and test sets.

Created on Mon Sep 14 16:10:33 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split


# Load the Wine dataset
X, y = load_wine(return_X_y=True)


# First reserve 20% of the complete dataset for final testing
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# Use 25% of the remaining 80% for validation:
# 0.25 * 0.80 = 0.20 of the complete dataset
X_train, X_val, y_train, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.25,
    stratify=y_dev,
    random_state=42
)

print("Size of training set:", len(y_train))
print("Size of validation set:", len(y_val))
print("Size of test set:", len(y_test))
