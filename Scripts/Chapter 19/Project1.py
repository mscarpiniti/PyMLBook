# -*- coding: utf-8 -*-
"""
This project addresses a regression problem using the California Housing dataset.
The objective is to predict median house values from a set of demographic and
geographical features while illustrating a complete regression workflow,
including data inspection, preprocessing, model comparison, cross-validation,
and final performance evaluation.

Created on Thu Jul 23 16:42:43 2026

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
from sklearn.datasets import fetch_california_housing

housing = fetch_california_housing(as_frame=True)
X = housing.data
y = housing.target

print(X.shape)
print(X.head())
print(y.describe())


# %%

import matplotlib.pyplot as plt
import seaborn as sns

eda = X.copy()
eda["MedHouseVal"] = y

eda.hist(bins=50, figsize=(14, 9))
plt.tight_layout()

plt.figure(figsize=(9, 7))
sns.heatmap(eda.corr(numeric_only=True),
            cmap="Blues",
            annot=True,
            fmt=".2f")
plt.tight_layout()

# A pairplot of all 20,640 observations is unnecessarily expensive.
eda_sample = eda.sample(n=1500, random_state=42)
sns.pairplot(eda_sample, corner=True, diag_kind="hist")

sns.pairplot(eda_sample, diag_kind="hist")


# %%

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)

# %%

from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_regression
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

models = {
    "Median baseline": DummyRegressor(strategy="median"),

    "Ridge": make_pipeline(
        StandardScaler(),
        Ridge(alpha=1.0)
    ),

    "kNN": make_pipeline(
        StandardScaler(),
        KNeighborsRegressor(n_neighbors=15, weights="distance")
    ),

    "RBF SVR": make_pipeline(
        StandardScaler(),
        SVR(C=10.0, epsilon=0.10, gamma="scale")
    ),

    "F-test + Ridge": Pipeline([
        ("scaler", StandardScaler()),
        ("select", SelectKBest(score_func=f_regression, k=4)),
        ("regressor", Ridge(alpha=1.0))
    ]),

    "PCA + Ridge": Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=0.95)),
        ("regressor", Ridge(alpha=1.0))
    ]),

    "Random forest": RandomForestRegressor(
        n_estimators=300,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1
    ),

    "Histogram gradient boosting": HistGradientBoostingRegressor(
        learning_rate=0.08,
        max_iter=300,
        random_state=42
    )
}


# %%

from sklearn.model_selection import KFold


cv = KFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2"
}

cv_results = compare_models(
    models,
    X_train,
    y_train,
    cv=cv,
    scoring=scoring,
    loss_metrics={"mae", "rmse"}
)

cv_results = cv_results.sort_values("mae_mean")
print(cv_results[
    ["model", "mae_mean", "mae_std",
     "rmse_mean", "r2_mean", "fit_time_mean"]
])

# %%

import numpy as np
from sklearn.base import clone
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

best_name = cv_results.iloc[0]["model"]
best_regressor = clone(models[best_name])
best_regressor.fit(X_train, y_train)

y_pred = best_regressor.predict(X_test)

test_mae = mean_absolute_error(y_test, y_pred)
test_rmse = np.sqrt(mean_squared_error(y_test, y_pred))
test_r2 = r2_score(y_test, y_pred)

print("Selected workflow:", best_name)
print(f"Test MAE:  {test_mae:.3f}")
print(f"Test RMSE: {test_rmse:.3f}")
print(f"Test R2:   {test_r2:.3f}")

# %%

import matplotlib.pyplot as plt

limits = [
    min(y_test.min(), y_pred.min()),
    max(y_test.max(), y_pred.max())
]

plt.figure(figsize=(6, 6))
plt.scatter(y_test, y_pred, alpha=0.25)
plt.plot(limits, limits, "--", label="Ideal prediction")
plt.xlim(limits)
plt.ylim(limits)
plt.xlabel("Actual median house value")
plt.ylabel("Predicted median house value")
plt.title(best_name)
plt.grid()
plt.legend()
plt.tight_layout()

# %%

import sklearn
from joblib import dump, load

artifact = {
    "model": best_regressor,
    "feature_names": list(X_train.columns),
    "sklearn_version": sklearn.__version__
}

dump(artifact, "../data/saved/california_housing.joblib")

loaded_artifact = load("../data/saved/california_housing.joblib")
loaded_model = loaded_artifact["model"]
new_predictions = loaded_model.predict(X_test.iloc[:3])
print(new_predictions)
