# -*- coding: utf-8 -*-
"""
This project considers face recognition using the Labeled Faces in the Wild dataset.
Principal Component Analysis is used to obtain a compact eigenface representation,
which is subsequently combined with a Support Vector Machine to perform identity
classification and illustrate dimensionality reduction, model selection, and
evaluation in an image-analysis problem.

Created on Thu Jul 23 17:53:01 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import fetch_lfw_people
import matplotlib.pyplot as plt

faces = fetch_lfw_people(
    min_faces_per_person=60,
    resize=0.4
)

n_samples, image_height, image_width = faces.images.shape

X = faces.data
y = faces.target
target_names = faces.target_names

print(X.shape)
print(faces.images.shape)
print(target_names)

fig, axes = plt.subplots(3, 5, figsize=(10, 7))

for i, ax in enumerate(axes.flat):
    ax.imshow(faces.images[i], cmap="bone")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel(
        target_names[faces.target[i]]
    )

plt.tight_layout()

# %%

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)

face_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(
        n_components=150,
        svd_solver="randomized",
        whiten=True,
        random_state=42
    )),
    ("svc", SVC(
        kernel="rbf",
        class_weight="balanced"
    ))
])

# %%

from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import GridSearchCV

param_grid = {
    "svc__C": [1e3, 1e4, 1e5],
    "svc__gamma": [1e-4, 1e-3, 1e-2]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

search = GridSearchCV(
    face_pipeline,
    param_grid=param_grid,
    scoring="balanced_accuracy",
    cv=cv,
    n_jobs=-1,
    refit=True
)

search.fit(X_train, y_train)

print(search.best_params_)
print(search.best_score_)


# %%

from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay

best_face_model = search.best_estimator_
y_pred = best_face_model.predict(X_test)

print(classification_report(
    y_test,
    y_pred,
    target_names=target_names,
    digits=3,
    zero_division=0
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred,
    display_labels=target_names,
    xticks_rotation=90,
    cmap="Blues"
)
plt.tight_layout()


# %%

def plot_face_predictions(
    X_test,
    y_test,
    y_pred,
    target_names,
    image_height,
    image_width,
    title,
    n_rows=4,
    n_columns=6
):
    fig, axes = plt.subplots(
        n_rows,
        n_columns,
        figsize=(10, 7)
    )

    for i, ax in enumerate(axes.flat):
        if i >= len(X_test):
            ax.axis("off")
            continue

        ax.imshow(
            X_test[i].reshape(
                image_height,
                image_width
            ),
            cmap="bone"
        )
        ax.set_xticks([])
        ax.set_yticks([])

        predicted_name = (
            target_names[y_pred[i]]
            .split()[-1]
        )

        colour = (
            "black"
            if y_pred[i] == y_test[i]
            else "red"
        )

        ax.set_xlabel(
            predicted_name,
            color=colour
        )

    fig.suptitle(title)
    plt.tight_layout()


plot_face_predictions(
    X_test,
    y_test,
    y_pred,
    target_names,
    image_height,
    image_width,
    "PCA--SVM predictions"
)


# %%

from sklearn.naive_bayes import GaussianNB

face_nb = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(
        n_components=150,
        svd_solver="randomized",
        whiten=True,
        random_state=42
    )),
    ("classifier", GaussianNB())
])

face_nb.fit(X_train, y_train)
y_pred_nb = face_nb.predict(X_test)

print(classification_report(
    y_test,
    y_pred_nb,
    target_names=target_names,
    digits=3,
    zero_division=0
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_nb,
    display_labels=target_names,
    xticks_rotation=90,
    cmap="Blues"
)
plt.tight_layout()

plot_face_predictions(
    X_test,
    y_test,
    y_pred_nb,
    target_names,
    image_height,
    image_width,
    "PCA--Gaussian NB predictions"
)
