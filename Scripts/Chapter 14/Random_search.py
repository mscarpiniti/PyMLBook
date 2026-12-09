# -*- coding: utf-8 -*-
"""
This example illustrates RandomizedSearchCV as an alternative to exhaustive
grid search. Hyperparameter configurations are sampled from probability
distributions, allowing a fixed computational budget to explore large or
continuous search spaces more efficiently.

Created on Fri Sep 18 23:30:27 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from scipy.stats import loguniform
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import RandomizedSearchCV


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

random_search = RandomizedSearchCV(
    estimator=pipe_svc,
    param_distributions=param_distributions,
    n_iter=40,
    scoring='accuracy',
    cv=cv,
    refit=True,
    random_state=42,
    n_jobs=-1
)

random_search.fit(X_train, y_train)

print(f'Best CV score: {random_search.best_score_:.3f}')
print(f'Best parameters: {random_search.best_params_}')
print(
    f'Test accuracy: '
    f'{random_search.score(X_test, y_test):.3f}'
)
