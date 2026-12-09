# -*- coding: utf-8 -*-
"""
This example extends ensemble learning to a regression problem using the
Scikit-learn Diabetes dataset.
A regularized linear model, a Random Forest regressor, and a Gradient Boosting
regressor are combined through a VotingRegressor, showing how numerical predictions
from heterogeneous models can be averaged to improve robustness and predictive
accuracy.

Created on Sun Sep 20 17:18:28 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import load_diabetes
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor, VotingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


X_reg, y_reg = load_diabetes(return_X_y=True)

X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(
    X_reg,
    y_reg,
    test_size=0.25,
    random_state=42
)

ridge = make_pipeline(StandardScaler(), Ridge(alpha=1.0))

forest = RandomForestRegressor(
    n_estimators=300,
    min_samples_leaf=3,
    n_jobs=-1,
    random_state=42
)

gradient_boost = GradientBoostingRegressor(
    n_estimators=200,
    learning_rate=0.05,
    max_depth=2,
    random_state=42
)

voting_reg = VotingRegressor(
    estimators=[
        ('ridge', ridge),
        ('forest', forest),
        ('boost', gradient_boost)
    ]
)

voting_reg.fit(X_train_r, y_train_r)
y_pred_r = voting_reg.predict(X_test_r)
print(root_mean_squared_error(y_test_r, y_pred_r))
