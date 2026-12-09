# -*- coding: utf-8 -*-
"""
This example applies Principal Component Analysis to obtain a lower-dimensional
linear representation of standardized data.
PCA identifies orthogonal directions of maximum variance and allows the original
variables to be replaced by a smaller set of components while quantifying the
fraction of variance retained.

Created on Fri Jul 24 12:37:24 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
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


# Apply PCA
pca = PCA(n_components=2)
# pca = PCA(n_components=0.9)   # Keep 90% of variance
Xtrain_pca = pca.fit_transform(Xtrain_std)
Xtest_pca  = pca.transform(Xtest_std)
print("Number of selected components:", pca.n_components_)

print("Percentage of variance explained:", sum(pca.explained_variance_ratio_))


# Use a Logistic Regression
clf = LogisticRegression()
clf.fit(Xtrain_pca, y_train)

y_pred = clf.predict(Xtest_pca)


# Evaluate the accuracy
acc = accuracy_score(y_test, y_pred)
print("Accuracy =", round(100*acc,2))


# Plot decision bounderies
disp = DecisionBoundaryDisplay.from_estimator(
    clf,
    Xtest_pca,
    response_method='predict',
    plot_method='pcolormesh',
    alpha=0.35,
    xlabel="PC 1",
    ylabel="PC 2",
)
disp.ax_.scatter(Xtest_pca[:, 0], Xtest_pca[:, 1], c=y_test, edgecolor='k')
disp.ax_.set_title("Decision regions")
plt.show()
