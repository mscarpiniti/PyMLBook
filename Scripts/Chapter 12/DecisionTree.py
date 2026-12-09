# -*- coding: utf-8 -*-
"""
This example illustrates classification with a shallow decision tree on the
Iris dataset. Tree-depth and leaf-size constraints are used to control model
complexity, while the fitted tree and its decision regions provide an
interpretable representation of the learned classification rules.

Created on Fri Jul 24 16:32:13 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.tree import DecisionTreeClassifier, plot_tree


# Load the dataset
iris = load_iris()
X = iris.data[:, 2:4]
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)


# Function for plotting decision bounderies
def plot_decision_regions(model, X, y, title):
    disp = DecisionBoundaryDisplay.from_estimator(
        model,
        X,
        response_method='predict',
        plot_method='pcolormesh',
        alpha=0.35,
        xlabel=iris.feature_names[2],
        ylabel=iris.feature_names[3],
    )
    disp.ax_.scatter(X[:, 0], X[:, 1], c=y, edgecolor='k')
    disp.ax_.set_title(title)
    plt.show()

# Use a Decision Tree
model = DecisionTreeClassifier(
    criterion='gini',
    max_depth=3,
    random_state=42
)

model.fit(X_train, y_train)
y_pred = model.predict(X_test)


# Evaluate the accuracy
accuracy = np.mean(y_pred == y_test)
print(f'Accuracy: {100 * accuracy:.2f}%')


# Plot the tree
plot_tree(
    model,
    feature_names=iris.feature_names[2:4],
    class_names=list(iris.target_names),
    filled=True
)
plt.show()


# Plot the decision bounderies
plot_decision_regions(model, X_test, y_test, "Decision tree")
