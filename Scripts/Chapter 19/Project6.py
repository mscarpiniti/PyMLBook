# -*- coding: utf-8 -*-
"""
This project addresses binary text classification for distinguishing spam from
legitimate SMS messages.
Raw text is converted into numerical representations using bag-of-words and
TF--IDF techniques, allowing different classification approaches to be compared
within a complete text-processing pipeline.

Created on Thu Jul 23 18:10:03 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import pandas as pd
from sklearn.model_selection import train_test_split

spam = pd.read_csv(
    "../data/SMSSpamCollection",
    sep="\t",
    header=None,
    names=["label", "text"]
)

spam["label"] = spam["label"].map({"ham": 0, "spam": 1})

print(spam.shape)
print(spam["label"].value_counts())
print(spam["label"].value_counts(normalize=True))


X_train, X_test, y_train, y_test = train_test_split(
    spam["text"],
    spam["label"],
    test_size=0.20,
    stratify=spam["label"],
    random_state=42
)

# %%

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline


bow_nb = Pipeline([
    ("vectorizer", CountVectorizer(
        min_df=2,
        ngram_range=(1, 1)
    )),
    ("classifier", MultinomialNB())
])

bow_nb.fit(X_train, y_train)
y_pred_nb = bow_nb.predict(X_test)
y_score_nb = bow_nb.predict_proba(X_test)[:, 1]


# %%

from sklearn.metrics import classification_report
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.metrics import average_precision_score, roc_auc_score


def evaluate_binary_classifier(y_true, y_pred, y_score):
    return {
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "roc_auc": roc_auc_score(y_true, y_score),
        "average_precision": average_precision_score(y_true, y_score)
    }

print(evaluate_binary_classifier(
    y_test,
    y_pred_nb,
    y_score_nb
))

print(classification_report(
    y_test,
    y_pred_nb,
    target_names=["ham", "spam"],
    digits=3
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_nb,
    display_labels=["ham", "spam"],
    cmap="Blues"
)


# %%

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import GridSearchCV

tfidf_lr = Pipeline([
    ("tfidf", TfidfVectorizer(
        strip_accents="unicode",
        lowercase=True
    )),
    ("classifier", LogisticRegression(
        max_iter=3000,
        class_weight="balanced"
    ))
])


param_grid = {
    "tfidf__ngram_range": [
        (1, 1),
        (1, 2)
    ],
    "tfidf__min_df": [1, 2, 5],
    "tfidf__sublinear_tf": [
        False,
        True
    ],
    "classifier__C": [
        0.1,
        1.0,
        10.0
    ]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

spam_search = GridSearchCV(
    tfidf_lr,
    param_grid=param_grid,
    scoring={
        "average_precision":
            "average_precision",
        "f1": "f1",
        "roc_auc": "roc_auc"
    },
    refit="average_precision",
    cv=cv,
    n_jobs=-1
)

spam_search.fit(X_train, y_train)

print(spam_search.best_params_)
print(spam_search.best_score_)


# %%

best_spam_model = spam_search.best_estimator_

y_pred_lr = best_spam_model.predict(X_test)
y_score_lr = best_spam_model.predict_proba(X_test)[:, 1]

print(evaluate_binary_classifier(
    y_test,
    y_pred_lr,
    y_score_lr
))

print(classification_report(
    y_test,
    y_pred_lr,
    target_names=["ham", "spam"],
    digits=3
))

ConfusionMatrixDisplay.from_predictions(
    y_test,
    y_pred_lr,
    display_labels=["ham", "spam"],
    cmap="Blues"
)

# %%

from joblib import dump

dump(best_spam_model, "../data/saved/spam_pipeline.joblib")


# %%

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier

hashing = HashingVectorizer(n_features=2**18, alternate_sign=False, norm="l2")

online_classifier = SGDClassifier(loss="log_loss", random_state=42)

classes = np.array([0, 1])
batch_size = 256

X_train_array = X_train.to_numpy()
y_train_array = y_train.to_numpy()

for start in range(0, len(X_train_array), batch_size):
    stop = start + batch_size

    X_batch = hashing.transform(X_train_array[start:stop])
    y_batch = y_train_array[start:stop]

    online_classifier.partial_fit(X_batch, y_batch, classes=classes)

X_test_hashed = hashing.transform(X_test)
y_pred_online = online_classifier.predict(X_test_hashed)

print(classification_report(
    y_test,
    y_pred_online,
    target_names=["ham", "spam"],
    digits=3
))
