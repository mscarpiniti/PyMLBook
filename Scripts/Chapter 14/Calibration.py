# -*- coding: utf-8 -*-
"""
This example shows how to simply construc a calibration curve for a classifier.

Created on Fri Sep 18 23:19:33 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.calibration import CalibratedClassifierCV, CalibrationDisplay
from sklearn.metrics import average_precision_score, brier_score_loss, classification_report
import matplotlib.pyplot as plt

X, y = make_classification(
    n_samples=4000,
    n_features=10,
    n_informative=6,
    n_redundant=2,
    weights=[0.92, 0.08],
    flip_y=0.01,
    random_state=1
)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=1
)

base_model = LogisticRegression(
    class_weight='balanced',
    max_iter=1000,
    random_state=1
)

model = CalibratedClassifierCV(
    estimator=base_model,
    method='sigmoid',
    cv=5
)

model.fit(X_train, y_train)

y_prob = model.predict_proba(X_test)[:, 1]
y_pred = (y_prob >= 0.5).astype(int)

print(classification_report(y_test, y_pred))
print('Average precision:', average_precision_score(y_test, y_prob))
print('Brier score:', brier_score_loss(y_test, y_prob))

CalibrationDisplay.from_predictions(y_test, y_prob, n_bins=10)
plt.grid()
plt.show()
