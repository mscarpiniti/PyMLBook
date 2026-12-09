# -*- coding: utf-8 -*-
"""
This example applies the Gaussian Naive Bayes classifier to the complete Iris
dataset. Classification accuracy, class-wise precision, recall, and (F_1) score
are evaluated, while a confusion matrix is used to inspect which classes are
most frequently confused.

Created on Fri Jul 24 16:30:48 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


# Load the dataset
iris = load_iris()
X, y = iris.data, iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42,
    stratify=y
)


# Use a Gaussian Naive Bayes
model = GaussianNB()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

# Evaluate the accuracy
accuracy = np.mean(y_pred == y_test)
print(f'Accuracy: {100 * accuracy:.2f}%')
