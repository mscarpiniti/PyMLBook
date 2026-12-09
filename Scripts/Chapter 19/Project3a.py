# -*- coding: utf-8 -*-
"""
This project investigates a classification problem in the presence of explicit
missing values using the Horse Colic dataset.
Different imputation strategies are compared within a complete processing pipeline
in order to study how missing-data treatment affects the final analysis.

Created on Thu Jul 23 17:22:37 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import pandas as pd
from sklearn.model_selection import train_test_split

url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/horse-colic.csv"

horse = pd.read_csv(
    url,
    header=None,
    na_values="?"
)

missing = horse.isna().sum()
missing_report = pd.DataFrame({
    "missing": missing,
    "percentage": 100 * missing / len(horse)
})

print(missing_report[
    missing_report["missing"] > 0
].sort_values("percentage", ascending=False))

X = horse.iloc[:, :-1].apply(pd.to_numeric, errors="coerce")
y = horse.iloc[:, -1].astype(int)

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)


# %%

# import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_validate

strategies = [
    "mean",
    "median",
    "most_frequent",
    "constant"
]

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

strategy_rows = []

for strategy in strategies:
    pipeline = make_pipeline(
        SimpleImputer(
            strategy=strategy,
            add_indicator=True
        ),
        RandomForestClassifier(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        )
    )

    scores = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "balanced_accuracy": "balanced_accuracy",
            "f1_macro": "f1_macro"
        },
        n_jobs=-1
    )

    strategy_rows.append({
        "strategy": strategy,
        "balanced_accuracy_mean":
            scores["test_balanced_accuracy"].mean(),
        "balanced_accuracy_std":
            scores["test_balanced_accuracy"].std(),
        "f1_macro_mean":
            scores["test_f1_macro"].mean()
    })

strategy_results = pd.DataFrame(
    strategy_rows
).sort_values(
    "balanced_accuracy_mean",
    ascending=False
)

print(strategy_results)

# %%

from joblib import dump, load
from sklearn.metrics import ConfusionMatrixDisplay, balanced_accuracy_score

best_strategy = strategy_results.iloc[0]["strategy"]

horse_pipeline = make_pipeline(
    SimpleImputer(
        strategy=best_strategy,
        add_indicator=True
    ),
    RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
)

horse_pipeline.fit(X_train, y_train)
y_pred = horse_pipeline.predict(X_test)

print(
    "Test balanced accuracy:",
    balanced_accuracy_score(y_test, y_pred)
)

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    cmap="Blues"
)

dump(horse_pipeline, "../data/saved/horse_colic_pipeline.joblib")

loaded_pipeline = load("../data/saved/horse_colic_pipeline.joblib")
print(loaded_pipeline.predict(X_test.iloc[:3]))
