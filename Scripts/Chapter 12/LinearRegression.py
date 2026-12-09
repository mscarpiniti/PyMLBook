# -*- coding: utf-8 -*-
"""
This example illustrates linear regression using Scikit-learn's LinearRegression
estimator on a synthetic one-dimensional dataset.
The fitted slope and intercept are inspected, predictions are generated for
unseen data, and the resulting model is evaluated using regression-specific
performance measures.

Created on Fri Jul 24 16:21:19 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression      # Step 1


# Toy datasey
rng = np.random.default_rng(42)
x = 10 * rng.random(80)
y = 2 * x - 1 + rng.normal(scale=1.0, size=x.size)

X = x.reshape(-1, 1)



# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42
)


# Use the Linear Regression
model = LinearRegression()          # Step 2
model.fit(X_train, y_train)         # Step 3
y_pred = model.predict(X_test)      # Step 4

print('Slope:', model.coef_[0])
print('Intercept:', model.intercept_)


# Evaluate errors
mae  = np.mean(np.abs(y_test - y_pred))
rmse = np.sqrt(np.mean((y_test - y_pred)**2))

print(f'MAE:  {mae:.3f}')
print(f'RMSE: {rmse:.3f}')


# Plot data oints and predicted model
x_grid = np.linspace(X.min(), X.max(), 200).reshape(-1, 1)
y_grid = model.predict(x_grid)

plt.scatter(X_train[:, 0], y_train, label='Training data')
plt.scatter(X_test[:, 0], y_test, label='Test data')
plt.plot(x_grid[:, 0], y_grid, label='Linear model')
plt.xlabel('$x$')
plt.ylabel('$y$')
plt.legend()
plt.show()
