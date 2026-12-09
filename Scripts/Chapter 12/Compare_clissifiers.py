# -*- coding: utf-8 -*-
"""
This example prepares the Iris dataset for a comparison of several classification
algorithms.
Only petal length and petal width are retained so that the resulting decision
regions can be visualized directly in a two-dimensional feature space.
This example compares several classification algorithms, including (k)-nearest
neighbors, the Perceptron, logistic regression, a multilayer perceptron, and
Support Vector Machines. Despite their very different internal mechanisms, all
models are trained, queried, and evaluated through the same Scikit-learn
estimator interface.

This example uses DecisionBoundaryDisplay to visualize the decision regions
produced by a fitted classifier. The predicted class regions are combined with
the original observations, providing an intuitive graphical representation of
how the classifier partitions the feature space.

Created on Fri Jul 24 16:27:39 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.inspection import DecisionBoundaryDisplay
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.svm import SVC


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



# Select different model to compare
models = {
    '3-NN': KNeighborsClassifier(n_neighbors=3),
    'Perceptron': Perceptron(max_iter=1000, random_state=42),
    'Logistic regression': LogisticRegression(max_iter=1000),
    'MLP': MLPClassifier(hidden_layer_sizes=(20,), max_iter=2000, random_state=42),
    'Linear SVM': SVC(kernel='linear', C=1.0),
		'Kernel SVM': SVC(kernel='rbf', C=1.0)
}


# Iterate over all selected models
for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    accuracy = np.mean(y_pred == y_test)

    print(f'{name}: {100 * accuracy:.2f}%')
    plot_decision_regions(model, X, y, name)
