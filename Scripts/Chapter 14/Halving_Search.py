# -*- coding: utf-8 -*-
"""

This example introduces successive halving as a resource-efficient strategy for
hyperparameter optimization. Many candidate configurations are initially evaluated
with a limited resource budget, after which poorly performing candidates are
progressively discarded and additional resources are allocated to the most
promising configurations.

Created on Fri Sep 18 23:33:43 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold

from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingGridSearchCV


X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipe_svc = make_pipeline(StandardScaler(), SVC())


c_values = np.logspace(-3, 3, 7)
gamma_values = np.logspace(-4, 1, 6)

param_grid = [
    {'svc__kernel': ['linear'], 'svc__C': c_values},
    {'svc__kernel': ['rbf'], 'svc__C': c_values, 'svc__gamma': gamma_values}
]


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

halv_search = HalvingGridSearchCV(
    estimator=pipe_svc,
    param_grid=param_grid,
    scoring='accuracy',
    cv=cv,
    refit=True,
    random_state=42,
    n_jobs=-1
)

halv_search.fit(X_train, y_train)

print(f'Best CV score: {halv_search.best_score_:.3f}')
print(f'Best parameters: {halv_search.best_params_}')
print(
    f'Test accuracy: '
    f'{halv_search.score(X_test, y_test):.3f}'
)


# %% Halving Random Search

import numpy as np
from scipy.stats import loguniform
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold

from sklearn.experimental import enable_halving_search_cv
from sklearn.model_selection import HalvingRandomSearchCV


X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

pipe_svc = make_pipeline(StandardScaler(), SVC())


param_distributions = [
    {'svc__kernel': ['linear'], 'svc__C': loguniform(1e-3, 1e3)},
    {
        'svc__kernel': ['rbf'],
        'svc__C': loguniform(1e-3, 1e3),
        'svc__gamma': loguniform(1e-4, 1e1)
    }
]


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

halv_search = HalvingRandomSearchCV(
    estimator=pipe_svc,
    param_distributions=param_distributions,
    scoring='accuracy',
    cv=cv,
    refit=True,
    random_state=42,
    n_jobs=-1
)

halv_search.fit(X_train, y_train)

print(f'Best CV score: {halv_search.best_score_:.3f}')
print(f'Best parameters: {halv_search.best_params_}')
print(
    f'Test accuracy: '
    f'{halv_search.score(X_test, y_test):.3f}'
)
