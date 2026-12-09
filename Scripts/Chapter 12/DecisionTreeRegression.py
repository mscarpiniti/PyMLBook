# -*- coding: utf-8 -*-
"""
This example applies a regression tree to a synthetic continuous-target problem. 
The feature space is recursively partitioned into regions with approximately
constant predictions, and the resulting model is evaluated using the mean
absolute error on unseen data.

Created on Fri Jul 24 16:36:59 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor


# Toy datasey
X, y = make_regression(
    n_samples=300,
    n_features=4,
    noise=20.0,
    random_state=42
)


# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)


# Use a Decision Tree for regression
model = DecisionTreeRegressor(
    criterion='squared_error',
    max_depth=5,
    min_samples_leaf=5,
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)


# Evaluate the mean absolute error
mae = np.mean(np.abs(y_test - y_pred))
print(f'Test MAE: {mae:.3f}')
