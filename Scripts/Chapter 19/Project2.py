# -*- coding: utf-8 -*-
"""
This project considers the Bank Marketing dataset, which contains both numerical
and categorical variables.
The objective is to predict whether a client will subscribe to a term deposit
while illustrating the preparation of heterogeneous data, the construction of
preprocessing pipelines, and the comparison of alternative classification methods.

Created on Thu Jul 23 17:05:02 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import pandas as pd
from sklearn.model_selection import cross_validate

def compare_models(models, X, y, cv, scoring, loss_metrics=()):
    """Evaluate multiple estimators with the same CV protocol."""
    rows = []

    for name, estimator in models.items():
        scores = cross_validate(
            estimator,
            X,
            y,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
            return_train_score=False
        )

        row = {
            "model": name,
            "fit_time_mean": scores["fit_time"].mean(),
            "fit_time_std": scores["fit_time"].std()
        }

        for metric_name in scoring:
            values = scores[f"test_{metric_name}"]
            if metric_name in loss_metrics:
                values = -values

            row[f"{metric_name}_mean"] = values.mean()
            row[f"{metric_name}_std"] = values.std()

        rows.append(row)

    return pd.DataFrame(rows)


# %%

from sklearn.model_selection import train_test_split

bank = pd.read_csv("../data/bank-full.csv", sep=";")

X = bank.drop(columns="y")
y = bank["y"].map({"no": 0, "yes": 1})

print(X.dtypes)
print(y.value_counts(normalize=True))


X = X.drop(columns="duration")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

# %%

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

numeric_features = X_train.select_dtypes(
    include=["number"]
).columns

categorical_features = X_train.select_dtypes(
    exclude=["number"]
).columns

numeric_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_preprocessor = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(
        handle_unknown="ignore",
        min_frequency=10
    ))
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_preprocessor, numeric_features),
    ("categorical", categorical_preprocessor,
     categorical_features)
])

# %%

from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

classifiers = {
    "Logistic regression": LogisticRegression(
        max_iter=3000,
        class_weight="balanced"
    ),

    "Linear SVM": LinearSVC(
        C=1.0,
        class_weight="balanced",
        random_state=42
    ),

    "Decision tree": DecisionTreeClassifier(
        max_depth=8,
        class_weight="balanced",
        random_state=42
    ),

    "Random forest": RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=3,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )
}

bank_models = {
    name: Pipeline([
        ("preprocessor", clone(preprocessor)),
        ("classifier", classifier)
    ])
    for name, classifier in classifiers.items()
}


# %%

from sklearn.model_selection import StratifiedKFold

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = {
    "balanced_accuracy": "balanced_accuracy",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision"
}

bank_results = compare_models(
    bank_models,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring
)

bank_results = bank_results.sort_values(
    "average_precision_mean",
    ascending=False
)

print(bank_results[
    ["model", "balanced_accuracy_mean",
     "f1_mean", "roc_auc_mean",
     "average_precision_mean"]
])


# %%

from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report
)

best_name = bank_results.iloc[0]["model"]
best_classifier = clone(bank_models[best_name])
best_classifier.fit(X_train, y_train)

y_pred = best_classifier.predict(X_test)

print("Selected workflow:", best_name)
print(classification_report(
    y_test,
    y_pred,
    target_names=["no", "yes"],
    digits=3
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=["no", "yes"],
    cmap="Blues"
)


# %%

from joblib import dump

dump(best_classifier, "../data/saved/bank_marketing_pipeline.joblib")
