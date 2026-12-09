# -*- coding: utf-8 -*-
"""
This example illustrates stacked generalization by combining heterogeneous
classifiers through a second-level meta-model.
The meta-learner is trained from out-of-fold predictions of the base estimators,
avoiding information leakage and allowing the ensemble to learn how the individual
model outputs should be combined.

Created on Sun Sep 20 17:17:33 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)


base_estimators = [
    ('logistic', make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=42)
    )),
    ('svm', make_pipeline(
        StandardScaler(),
        SVC(C=2.0, probability=True, random_state=42)
    )),
    ('forest', RandomForestClassifier(
        n_estimators=200,
        min_samples_leaf=2,
        random_state=42
    ))
]

stack_clf = StackingClassifier(
    estimators=base_estimators,
    final_estimator=LogisticRegression(max_iter=2000),
    cv=5,
    stack_method='auto',
    passthrough=False,
    n_jobs=-1
)

stack_clf.fit(X_train, y_train)
y_pred = stack_clf.predict(X_test)
print(accuracy_score(y_test, y_pred))
