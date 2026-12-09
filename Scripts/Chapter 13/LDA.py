# -*- coding: utf-8 -*-
"""
This example applies Linear Discriminant Analysis (LDA) as a supervised
dimensionality-reduction technique.
LDA constructs directions that increase separation among known classes relative
to within-class variability, producing a compact representation specifically
designed to preserve discriminative information.

Created on Fri Jul 24 16:41:32 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.inspection import DecisionBoundaryDisplay
import matplotlib.pyplot as plt


# Load the dataset
wine = load_wine()

X = wine.data
y = wine.target


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)


# Stardardize the dataset
std = StandardScaler()

Xtrain_std = std.fit_transform(X_train)
Xtest_std = std.transform(X_test)


# Apply LDA
lda = LDA(n_components=2)
Xtrain_lda = lda.fit_transform(Xtrain_std, y_train)
Xtest_lda  = lda.transform(Xtest_std)

print("Explained variance ratio:", sum(lda.explained_variance_ratio_))


# Use a Logistic Regression
clf = LogisticRegression()
clf.fit(Xtrain_lda, y_train)

y_pred = clf.predict(Xtest_lda)


# Evaluate the accuracy
acc = accuracy_score(y_test, y_pred)
print("Accuracy =", round(100*acc,2))


# Plot decision bounderies
disp = DecisionBoundaryDisplay.from_estimator(
    clf,
    Xtest_lda,
    response_method='predict',
    plot_method='pcolormesh',
    alpha=0.35,
    xlabel="LD 1",
    ylabel="LD 2",
)
disp.ax_.scatter(Xtest_lda[:, 0], Xtest_lda[:, 1], c=y_test, edgecolor='k')
disp.ax_.set_title("Decision regions")
plt.show()
