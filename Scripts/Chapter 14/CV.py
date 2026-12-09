# -*- coding: utf-8 -*-
"""
This example implements stratified (k)-fold cross-validation explicitly using
the Breast Cancer Wisconsin dataset.
The model is repeatedly trained and evaluated on different folds, illustrating
how cross-validation provides a more stable estimate of generalization performance
than a single validation split.

Created on Fri Sep 18 23:15:43 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold


X, y = load_breast_cancer(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))


cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scores = []
for fold, (train_idx, val_idx) in enumerate(
        cv.split(X_train, y_train), start=1):

    pipe.fit(X_train[train_idx], y_train[train_idx])
    score = pipe.score(X_train[val_idx], y_train[val_idx])
    scores.append(score)

    distribution = np.bincount(y_train[val_idx])
    print(
        f'Fold {fold}: class distribution={distribution}, '
        f'accuracy={score:.3f}'
    )

print(
    f'CV accuracy: {np.mean(scores):.3f} '
    f'+/- {np.std(scores):.3f}'
)


# %% The cross_val_score function

"""
This example performs the same cross-validation procedure using Scikit-learn's
cross_val_score function. It illustrates how a complete preprocessing and
classification pipeline can be evaluated consistently across several folds with
a compact implementation.
"""

from sklearn.model_selection import cross_val_score

scores = cross_val_score(
    estimator=pipe,
    X=X_train,
    y=y_train,
    scoring='accuracy',
    cv=cv,
    n_jobs=-1
)

print(f'Fold scores: {scores}')
print(
    f'CV accuracy: {scores.mean():.3f} '
    f'+/- {scores.std():.3f}'
)


# %% Several metrics with cross_validate

"""
This example uses cross_validate to assess a classification model with several
performance measures simultaneously. Accuracy, precision, recall, and (F_1) score
are evaluated over the same cross-validation folds, providing a more complete
characterization of model behavior.
"""

from sklearn.model_selection import cross_validate

results = cross_validate(
    pipe,
    X_train,
    y_train,
    scoring=['accuracy', 'precision', 'recall', 'f1'],
    cv=cv,
    n_jobs=-1
)

print(results['test_accuracy'].mean())
print(results['test_f1'].mean())


# %% RepeatedStratifiedKFold

"""
This example extends ordinary stratified cross-validation by repeating the entire
partitioning procedure several times with different splits. The resulting collection
of scores provides a more robust view of the variability of the estimated
generalization performance.
"""

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.model_selection import cross_val_score

repeated_cv = RepeatedStratifiedKFold(
    n_splits=5,
    n_repeats=3,
    random_state=42
)

scores = cross_val_score(
    pipe,
    X_train,
    y_train,
    scoring='accuracy',
    cv=repeated_cv,
    n_jobs=-1
)

print(f'Number of scores: {scores.size}')
print(
    f'Repeated CV accuracy: {scores.mean():.3f} '
    f'+/- {scores.std():.3f}'
)



# %% Regression

"""
This example applies (k)-fold cross-validation to a regression problem using the
Scikit-learn Diabetes dataset. A standardized Ridge regression model is evaluated
through the root mean squared error, illustrating both regression-specific
cross-validation and Scikit-learn's convention of representing loss functions
through negative scorers.
"""

from sklearn.datasets import load_diabetes
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X_reg, y_reg = load_diabetes(return_X_y=True)

regressor = make_pipeline(StandardScaler(), Ridge(alpha=1.0))

cv_reg = KFold(n_splits=5, shuffle=True, random_state=42)

neg_rmse = cross_val_score(
    regressor,
    X_reg,
    y_reg,
    scoring='neg_root_mean_squared_error',
    cv=cv_reg
)

rmse = -neg_rmse
print(f'CV RMSE: {rmse.mean():.3f} +/- {rmse.std():.3f}')
