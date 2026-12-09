# -*- coding: utf-8 -*-
"""
This project addresses the multiclass classification of handwritten digits
using the Scikit-learn Digits dataset.
In addition to comparing different classifiers, the project emphasizes visualization
of the high-dimensional data and detailed error analysis through class-wise metrics,
confusion matrices, and inspection of individual misclassified images.

Created on Thu Jul 23 17:45:14 2026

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

from sklearn.datasets import load_digits

digits = load_digits()
X = digits.data
y = digits.target

print(digits.images.shape)
print(X.shape)


# %%

import matplotlib.pyplot as plt

fig, axes = plt.subplots(
    10,
    10,
    figsize=(8, 8),
    subplot_kw={"xticks": [], "yticks": []},
    gridspec_kw={
        "hspace": 0.1,
        "wspace": 0.1
    }
)

for i, ax in enumerate(axes.flat):
    ax.imshow(
        digits.images[i],
        cmap="binary",
        interpolation="nearest"
    )
    ax.text(
        0.05,
        0.05,
        str(digits.target[i]),
        color="green",
        transform=ax.transAxes
    )

plt.tight_layout()

# %%

from sklearn.manifold import Isomap

embedding = Isomap(
    n_components=2,
    n_neighbors=10
).fit_transform(X)

plt.figure(figsize=(7, 6))
scatter = plt.scatter(
    embedding[:, 0],
    embedding[:, 1],
    c=y,
    s=12,
    alpha=0.7,
    cmap="Spectral"
)
plt.colorbar(scatter, label="Digit")
plt.xlabel("Isomap component 1")
plt.ylabel("Isomap component 2")
plt.tight_layout()

# %%

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import StratifiedKFold


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)

digit_models = {
    "Gaussian NB": GaussianNB(),
    "Random forest": RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

digit_results = compare_models(
    digit_models,
    X_train,
    y_train,
    cv=cv,
    scoring={
        "accuracy": "accuracy",
        "f1_macro": "f1_macro"
    }
)

print(digit_results)


# %%

from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report
from sklearn.metrics import ConfusionMatrixDisplay


predictions = {}

for name, model in digit_models.items():
    fitted_model = clone(model)
    fitted_model.fit(X_train, y_train)

    y_pred = fitted_model.predict(X_test)
    predictions[name] = y_pred

    print("\n", name)
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred, digits=3))

    ConfusionMatrixDisplay.from_predictions(y_test, y_pred, cmap="Blues")
    plt.title(name)


# %%

def plot_digit_predictions(
    X_test,
    y_test,
    y_pred,
    title,
    n_images=100
):
    n_images = min(n_images, len(X_test))

    fig, axes = plt.subplots(
        10,
        10,
        figsize=(8, 8),
        subplot_kw={"xticks": [], "yticks": []},
        gridspec_kw={
            "hspace": 0.1,
            "wspace": 0.1
        }
    )

    for i, ax in enumerate(axes.flat):
        if i >= n_images:
            ax.axis("off")
            continue

        ax.imshow(
            X_test[i].reshape(8, 8),
            cmap="binary",
            interpolation="nearest"
        )

        colour = (
            "green"
            if y_pred[i] == y_test[i]
            else "red"
        )

        ax.text(
            0.05,
            0.05,
            str(y_pred[i]),
            color=colour,
            transform=ax.transAxes
        )

    fig.suptitle(title)
    plt.tight_layout()


plot_digit_predictions(
    X_test,
    y_test,
    predictions["Gaussian NB"],
    "Gaussian Naive Bayes"
)

plot_digit_predictions(
    X_test,
    y_test,
    predictions["Random forest"],
    "Random forest"
)
