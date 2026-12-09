# -*- coding: utf-8 -*-
"""
This example illustrates bootstrap aggregation using a decision tree as the base
learner. Multiple trees are trained independently on randomized versions of the
training data and their predictions are aggregated, showing how bagging can
reduce the variance of an unstable learner while also enabling out-of-bag
performance estimation.

Created on Sun Sep 20 17:14:17 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.ensemble import BaggingClassifier
from sklearn.tree import DecisionTreeClassifier


X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)


base_tree = DecisionTreeClassifier(min_samples_leaf=2, random_state=42)

bag_clf = BaggingClassifier(
    estimator=base_tree,
    n_estimators=200,
    max_samples=1.0,
    max_features=1.0,
    bootstrap=True,
    oob_score=True,
    n_jobs=-1,
    random_state=42
)

bag_clf.fit(X_train, y_train)
y_pred = bag_clf.predict(X_test)

print('OOB accuracy:', bag_clf.oob_score_)
test_accuracy = accuracy_score(y_test, y_pred)
print('Test accuracy:', test_accuracy)
