# -*- coding: utf-8 -*-
"""
This example illustrates systematic hyperparameter optimization using GridSearchCV.
Linear and RBF Support Vector Machines are compared over logarithmically spaced
values of their principal hyperparameters, while all candidate configurations are
evaluated exclusively through cross-validation on the development data.

Created on Fri Sep 18 23:21:06 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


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

grid_search = GridSearchCV(
    estimator=pipe_svc,
    param_grid=param_grid,
    scoring='accuracy',
    cv=cv,
    refit=True,
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print(f'Best CV score: {grid_search.best_score_:.3f}')
print(f'Best parameters: {grid_search.best_params_}')

test_score = grid_search.score(X_test, y_test)
print(f'Test accuracy: {test_score:.3f}')


# %% Nested Grid search

"""
This example combines GridSearchCV with an outer cross-validation loop.
The experiment demonstrates how hyperparameter optimization can itself be treated
as part of the learning algorithm and evaluated without reusing the same
validation data for both model selection and performance estimation.
"""

from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import cross_val_score

inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=1)

outer_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=2)

nested_search = GridSearchCV(
    estimator=pipe_svc,
    param_grid=param_grid,
    scoring='accuracy',
    cv=inner_cv,
    n_jobs=-1
)

nested_scores = cross_val_score(
    nested_search,
    X_train,
    y_train,
    scoring='accuracy',
    cv=outer_cv,
    n_jobs=-1
)

print(
    f'Nested CV accuracy: {nested_scores.mean():.3f} '
    f'+/- {nested_scores.std():.3f}'
)
