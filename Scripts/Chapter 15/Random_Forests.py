# -*- coding: utf-8 -*-
"""
This example applies a Random Forest classifier to the Breast Cancer dataset.
The method combines bootstrap sampling with random feature selection at each split,
thereby decorrelating the individual decision trees and producing a robust
ensemble with reduced variance.

Created on Sun Sep 20 17:14:53 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.ensemble import RandomForestClassifier


X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)


forest_clf = RandomForestClassifier(
    n_estimators=300,
    max_features='sqrt',
    min_samples_leaf=2,
    bootstrap=True,
    oob_score=True,
    class_weight='balanced',
    n_jobs=-1,
    random_state=42
)

forest_clf.fit(X_train, y_train)
y_pred = forest_clf.predict(X_test)

print('OOB accuracy:', forest_clf.oob_score_)
test_accuracy = accuracy_score(y_test, y_pred)
print('Test accuracy:', test_accuracy)


# %% Permutation importance

"""
This example investigates feature relevance using a trained Random Forest model.
Impurity-based feature importance is compared with permutation importance,
illustrating two different ways of assessing how strongly individual variables
contribute to predictive performance.
"""

import numpy as np
from sklearn.inspection import permutation_importance

result = permutation_importance(
    forest_clf,
    X_test,
    y_test,
    scoring='accuracy',
    n_repeats=20,
    n_jobs=-1,
    random_state=42
)

order = np.argsort(result.importances_mean)[::-1]
for idx in order[:10]:
    print(idx, result.importances_mean[idx])
