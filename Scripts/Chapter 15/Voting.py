# -*- coding: utf-8 -*-
"""
This example illustrates ensemble classification through soft voting.
Logistic regression, a support vector machine, and a decision tree are trained
as heterogeneous base learners, and their class-probability estimates are
combined to obtain a final prediction that exploits complementary modeling
assumptions.

Created on Sun Sep 20 17:13:05 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

from sklearn.ensemble import VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier


X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)


lr = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=2000, random_state=42)
)

svc = make_pipeline(
    StandardScaler(),
    SVC(C=2.0, probability=True, random_state=42)
)

tree = DecisionTreeClassifier(max_depth=4, random_state=42)

estimators = [('logistic', lr), ('svm', svc), ('tree', tree)]

voting_clf = VotingClassifier(estimators=estimators, voting='soft')

voting_clf.fit(X_train, y_train)
y_pred = voting_clf.predict(X_test)
print(accuracy_score(y_test, y_pred))
