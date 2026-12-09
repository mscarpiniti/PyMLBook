# -*- coding: utf-8 -*-
"""
This example illustrates the use of learning curves to analyze the generalization
behavior of a machine-learning model. Logistic regression is applied to the
Wisconsin Breast Cancer dataset, and the training and cross-validation scores
are monitored as the amount of training data increases in order to identify
possible high-bias or high-variance behavior.

Created on Mon Sep 14 16:15:11 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, learning_curve, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


X, y = load_breast_cancer(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    stratify=y,
    random_state=42,
)

pipe = make_pipeline(
    StandardScaler(),
    LogisticRegression(max_iter=5000, random_state=1),
)

cv = StratifiedKFold(n_splits=10, shuffle=True, random_state=1)

train_sizes, train_scores, valid_scores = learning_curve(
    estimator=pipe,
    X=X_train,
    y=y_train,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
)


train_mean = np.mean(train_scores, axis=1)
train_std = np.std(train_scores, axis=1)
valid_mean = np.mean(valid_scores, axis=1)
valid_std = np.std(valid_scores, axis=1)


plt.figure()
plt.plot(train_sizes, train_mean, marker='o', label='Training accuracy')
plt.fill_between(
    train_sizes,
    train_mean - train_std,
    train_mean + train_std,
    alpha=0.15,
)
plt.plot(train_sizes, valid_mean, ls='--', color='green', marker='s', label='Validation accuracy')
plt.fill_between(
    train_sizes,
    valid_mean - valid_std,
    valid_mean + valid_std,
    alpha=0.15,
    color="green",
)
plt.xlabel('Number of training samples')
plt.ylabel('Accuracy')
plt.grid()
plt.legend(loc="lower right")
plt.ylim(0.8, 1.03)
plt.tight_layout()
plt.show()


# %% Using the LearningCurveDisplay function

"""
This example shows a compact Scikit-learn implementation of learning-curve
analysis using LearningCurveDisplay. The training and validation performance are
evaluated for progressively larger training sets, providing a convenient
graphical diagnostic for determining whether additional data are likely to
improve generalization.
"""

from sklearn.model_selection import LearningCurveDisplay

LearningCurveDisplay.from_estimator(
    pipe,
    X_train,
    y_train,
    train_sizes=np.linspace(0.1, 1.0, 10),
    cv=cv,
    scoring='accuracy',
    n_jobs=-1,
    score_name='Accuracy',
)
plt.tight_layout()
plt.show()
