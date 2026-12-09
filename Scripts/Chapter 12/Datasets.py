# -*- coding: utf-8 -*-
"""
This example illustrates how to load a dataset distributed directly with
Scikit-learn or hosted on OpenML, and illustrates how a supervised dataset can
be divided into independent training and test subsets.

Created on Tue Dec  8 22:29:22 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""


# %% Loading built-in Scikit-learn datasets
"""
This example illustrates how to load a dataset distributed directly with Scikit-learn.
The Iris dataset is accessed through load_iris(), and the returned Bunch object
is inspected to retrieve the feature matrix, target vector, feature names, and
class labels.
"""

from sklearn.datasets import load_iris

iris = load_iris()

print(iris.keys())
print(iris.data.shape)
print(iris.feature_names)
print(iris.target_names)


X = iris.data
y = iris.target

# Otherwise use directly:
# X, y = load_iris(return_X_y=True)



# %% Fetching external datasets
"""
This example illustrates how larger datasets can be downloaded through Scikit-learn
fetcher functions. The Labeled Faces in the Wild dataset is retrieved on demand
and subsequently cached locally, showing the distinction between built-in
dataset loaders and externally downloaded resources.
"""

from sklearn.datasets import fetch_lfw_people

people = fetch_lfw_people()



# %% Retrieving datasets from OpenML
"""
This example illustrates how Scikit-learn can access datasets hosted on OpenML.
A specific dataset name and version are requested so that the same data source
can be reproduced reliably in later experiments.
"""

from sklearn.datasets import fetch_openml

mice = fetch_openml(name='miceprotein', version=4, as_frame=True)



# %% Training--test splitting
"""
This example illustrates how a supervised dataset can be divided into independent
training and test subsets using train_test_split. Stratification is used to
approximately preserve the original class proportions, while a fixed random
seed makes the split reproducible.
"""

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.33,
    random_state=42,
    stratify=y
)
