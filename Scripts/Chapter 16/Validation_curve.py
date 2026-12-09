# -*- coding: utf-8 -*-
"""
This example illustrates the use of validation curves to study how model
complexity depends on a hyperparameter. For logistic regression, the inverse
regularization parameter (C) is varied over several orders of magnitude,
allowing the training and cross-validation scores to reveal the transition from
excessive regularization and possible underfitting to weaker regularization and
potentially increased variance.

Created on Mon Sep 14 16:27:58 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split, validation_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    stratify=y,
    random_state=1,
)

pipe = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000, random_state=1),
)

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)

param_range = np.logspace(-4, 2, 7)

train_scores, valid_scores = validation_curve(
    estimator=pipe,
    X=X_train,
    y=y_train,
    param_name='logisticregression__C',
    param_range=param_range,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
)

train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
valid_mean = np.mean(valid_scores, axis=1)
valid_std = np.std(valid_scores, axis=1)

plt.figure()
plt.semilogx(param_range, train_mean, marker='o', label='Training accuracy')
plt.fill_between(
    param_range,
    train_mean - train_std,
    train_mean + train_std,
    alpha=0.15,
)
plt.semilogx(param_range, valid_mean, ls='--', color='green', marker='s', label='Validation accuracy')
plt.fill_between(
    param_range,
    valid_mean - valid_std,
    valid_mean + valid_std,
    alpha=0.15,
    color='green',
)
plt.xlabel(r'Inverse regularization strength $C$')
plt.ylabel('Accuracy')
plt.grid()
plt.legend(loc="lower right")
plt.tight_layout()
plt.show()


# %% Using the ValidationCurveDisplay function

"""
This example uses Scikit-learn's ValidationCurveDisplay to visualize the effect
of the regularization parameter on logistic-regression performance.
The resulting curves provide a compact way to identify a region in which validation
performance is high while the gap between training and validation scores remains limited.
"""

from sklearn.model_selection import ValidationCurveDisplay

ValidationCurveDisplay.from_estimator(
    pipe,
    X_train,
    y_train,
    param_name='logisticregression__C',
    param_range=param_range,
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    score_name='Accuracy',
)
plt.tight_layout()
plt.show()
