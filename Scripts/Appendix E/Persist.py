# -*- coding: utf-8 -*-
"""
This example illustrates how a complete fitted Scikit-learn pipeline can be saved
and subsequently restored using joblib.
Persisting both preprocessing operations and the final estimator ensures that
future predictions use exactly the transformations learned during training.

Created on Wed Sep 23 11:47:06 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""


from pathlib import Path
import joblib

import random
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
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

scaler = StandardScaler()

model = RandomForestClassifier(
    n_estimators=200,
    random_state=SEED,
    n_jobs=1
)

pipe = make_pipeline(scaler, model)

pipe.fit(X_train, y_train)


model_file = Path("../data/artifacts/model.joblib")
model_file.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(pipe, model_file)
loaded_pipe = joblib.load(model_file)

y_pred = loaded_pipe.predict(X_test)

print("Accuracy =", np.mean(y_pred == y_test))
