# -*- coding: utf-8 -*-
"""
This example investigates feature relevance using a trained Decision tree model.
Impurity-based feature importance is compared with permutation importance,
illustrating two different ways of assessing how strongly individual variables
contribute to predictive performance.

Created on Fri Sep 18 23:20:24 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

data = load_breast_cancer()
X, y = data.data, data.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=1
)

model = DecisionTreeClassifier(max_depth=5)
model.fit(X_train, y_train)

result = permutation_importance(
    model,
    X_test,
    y_test,
    scoring='balanced_accuracy',
    n_repeats=20,
    random_state=1,
    n_jobs=-1
)

order = np.argsort(result.importances_mean)[::-1]

for index in order[:10]:
    print(
    f'{data.feature_names[index]:30s} '
    f'{result.importances_mean[index]:.4f} '
    f'+/- {result.importances_std[index]:.4f}'
    )
