# -*- coding: utf-8 -*-
"""
This example illustrates the main metrics used to evaluate regression models.
Mean absolute error, mean squared error, root mean squared error, and the
coefficient of determination (R^2) are computed to show how different criteria
quantify complementary aspects of prediction error.

Created on Fri Sep 18 22:55:40 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor

from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import root_mean_squared_error
from sklearn.metrics import r2_score


X, y = fetch_california_housing(return_X_y=True)

X_train, X_test, y_train, y_true = train_test_split(X, y, test_size=0.2, random_state=42)

tree = DecisionTreeRegressor(max_depth=10)

tree.fit(X_train, y_train)
y_pred = tree.predict(X_test)


# Evaluate metrics
mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = root_mean_squared_error(y_true, y_pred)
r2 = r2_score(y_true, y_pred)

print("MAE:", round(mae, 2))
print("MSE:", round(mse, 2))
print("RMSE:", round(rmse, 2))
print("R2:", round(r2, 2))
