# -*- coding: utf-8 -*-
"""
Created on Sun Sep 20 18:31:13 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.ensemble import IsolationForest
from sklearn.metrics import confusion_matrix


rng = np.random.default_rng(1)

X_normal, _ = make_blobs(
    n_samples=500,
    centers=[(-2, -2), (2, 2)],
    cluster_std=0.8,
    random_state=1
)

X_anomaly = rng.uniform(low=-7.0, high=7.0, size=(30, 2))

X = np.vstack((X_normal, X_anomaly))

# Scikit-learn uses 1 for inliers and -1 for outliers.
y_true = np.concatenate((
    np.ones(len(X_normal), dtype=int),
    -np.ones(len(X_anomaly), dtype=int)
))

model = IsolationForest(
    contamination=len(X_anomaly) / len(X),
    random_state=1
)

y_pred = model.fit_predict(X)

print(confusion_matrix(y_true, y_pred, labels=[1, -1]))


plt.figure()
plt.scatter(
    X[y_pred == 1, 0],
    X[y_pred == 1, 1],
    label='Inlier'
)
plt.scatter(
    X[y_pred == -1, 0],
    X[y_pred == -1, 1],
    marker='x',
    label='Anomaly'
)
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.title("Anomaly detection")
plt.legend()
plt.show()



# %% Novelty detection

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

novelty_detector = make_pipeline(
    StandardScaler(),
    OneClassSVM(kernel='rbf', gamma='scale', nu=0.05)
)

novelty_detector.fit(X_normal)
y_pred = novelty_detector.predict(X)

print(confusion_matrix(y_true, y_pred, labels=[1, -1]))

plt.scatter(
    X[y_pred == 1, 0],
    X[y_pred == 1, 1],
    label='Inlier'
)
plt.scatter(
    X[y_pred == -1, 0],
    X[y_pred == -1, 1],
    marker='x',
    label='Anomaly'
)
plt.title("Novelty detection")
plt.xlabel('Feature 1')
plt.ylabel('Feature 2')
plt.legend()
plt.show()
