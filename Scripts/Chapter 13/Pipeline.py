# -*- coding: utf-8 -*-
"""
This example illustrates how multiple preparation and modeling steps can be 
combined into a single Scikit-learn Pipeline. Standardization, dimensionality 
reduction, and classification are fitted and applied in the correct sequence, 
reducing the risk of inconsistent transformations and information leakage.

Created on Tue Dec  8 20:44:53 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler as STD
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split


# Load and split the dataset
wine = load_wine()

X = wine.data
y = wine.target

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)


# Make a pipeline
estimators = [('std', STD()), ('reduce_dim', PCA()), ('svc', SVC())]
pipe = Pipeline(estimators)



# %% Using the make_pipeline function

from sklearn.pipeline import make_pipeline

pipe = make_pipeline(STD(), PCA(), SVC())


# Using the pipeline
pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)



# %% Pipeline parameters

"""
This example illustrates how individual parameters of a Scikit-learn pipeline 
can be accessed and modified using the step__parameter naming convention. 
The same mechanism allows preprocessing and model hyperparameters to be 
optimized jointly with tools such as GridSearchCV and RandomizedSearchCV.
"""

pipe.set_params(pca__n_components=3, svc__C=0.5)

