# -*- coding: utf-8 -*-
"""
This project studies the Pima Indians Diabetes dataset, where some physiologically
implausible zero values actually represent missing measurements.
The example illustrates how domain knowledge can be used to identify disguised
missing values and how imputation, scaling, and classification can be combined
in a reproducible pipeline.

Created on Thu Jul 23 17:28:27 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import pandas as pd
import numpy as np
from sklearn.datasets import fetch_openml
from sklearn.preprocessing import LabelEncoder

diabetes = fetch_openml(data_id=37, as_frame=True)

X = diabetes.data.apply(pd.to_numeric, errors="coerce")

y = LabelEncoder().fit_transform(diabetes.target)

print(X.head())
print(pd.Series(y).value_counts())


# %%

zero_as_missing = X.columns[[1, 2, 3, 4, 5]]

X = X.copy()
X.loc[:, zero_as_missing] = (
    X.loc[:, zero_as_missing]
     .replace(0, np.nan)
)

print(X.isna().sum())


# %%

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import ConfusionMatrixDisplay, classification_report


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)

diabetes_pipeline = make_pipeline(
    SimpleImputer(
        strategy="median",
        add_indicator=True
    ),
    StandardScaler(),
    LogisticRegression(
        max_iter=3000,
        class_weight="balanced"
    )
)

diabetes_pipeline.fit(X_train, y_train)
y_pred = diabetes_pipeline.predict(X_test)

print(classification_report(
    y_test,
    y_pred,
    digits=3
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    cmap="Blues"
)
