# -*- coding: utf-8 -*-
"""
This example illustrates how the main sources of randomness in a machine-learning
experiment can be controlled through explicit random seeds. Python, NumPy,
dataset splitting, and the estimator are configured consistently so that the
same experimental procedure can be repeated under the same conditions.

Created on Wed Sep 23 11:36:15 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""


import random
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier


SEED = 42

random.seed(SEED)
rng = np.random.default_rng(SEED)


X, y = load_wine(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=SEED
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=SEED,
    n_jobs=1
)
