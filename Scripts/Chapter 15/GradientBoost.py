# -*- coding: utf-8 -*-
"""
This example applies gradient boosting to a classification problem.
New decision trees are added sequentially to improve the current ensemble by
following the gradient of the loss function, while the learning rate, number of
estimators, subsampling, and early stopping control the complexity of the final
model.

Created on Sun Sep 20 17:14:59 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.ensemble import GradientBoostingClassifier


X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)


boost_clf = GradientBoostingClassifier(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=2,
    subsample=0.8,
    n_iter_no_change=15,
    validation_fraction=0.1,
    random_state=42
)

boost_clf.fit(X_train, y_train)
y_pred = boost_clf.predict(X_test)
print(accuracy_score(y_test, y_pred))
