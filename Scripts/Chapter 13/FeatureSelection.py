# -*- coding: utf-8 -*-
"""
This script shows main techniques for feature selection.

Created on Wed Jul 29 17:12:07 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# Import the wine dataset

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


X, y = load_wine(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, stratify=y, random_state=42)

std = StandardScaler()

X_train_std = std.fit_transform(X_train)
X_test_std = std.transform(X_test)



# %% L1-regularization
"""
This example illustrates embedded feature selection through (\ell_1)-regularized
logistic regression. The sparsity-inducing penalty drives some model coefficients
toward zero, allowing the classifier itself to identify and suppress less
informative variables.
"""

model = LogisticRegression(penalty='l1', C=0.1, solver='saga')
model.fit(X_train_std, y_train)

y_model = model.predict(X_test_std)
acc = accuracy_score(y_test, y_model)
print("Test accuracy: {}%".format(round(100*acc,2)))

print(model.coef_[0,:])  # only for first class



# %% SequentialFeatureSelector
"""
This example applies SequentialFeatureSelector to identify a reduced subset of
informative features. Variables are progressively added or removed according to
cross-validated model performance, illustrating a wrapper approach in which
feature selection is guided directly by a predictive estimator.
"""

from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.neighbors import KNeighborsClassifier

knn = KNeighborsClassifier(n_neighbors=5)
sfs = SequentialFeatureSelector(knn, n_features_to_select=3, direction='backward')
sfs.fit(X_train_std, y_train)

X_train_select = sfs.transform(X_train_std)
X_test_select  = sfs.transform(X_test_std)

knn.fit(X_train_select, y_train)

y_knn = knn.predict(X_test_select)
acc = accuracy_score(y_test, y_knn)
print("Test accuracy: {}%".format(round(100*acc,2)))



# %% Feature importance
"""
This example uses a Random Forest classifier to estimate the relative importance
of the input variables. The resulting feature ranking illustrates how tree-based
models can provide a model-dependent measure of relevance that can subsequently
support interpretation or feature selection.
"""

from sklearn.ensemble import RandomForestClassifier

clf = RandomForestClassifier()
clf.fit(X_train_std, y_train)

importance = clf.feature_importances_
print(importance)



# %% SelectFromModel
"""
This example illustrates feature selection using importance values produced by a
previously fitted estimator. SelectFromModel retains only those variables whose
importance exceeds a prescribed threshold, providing a convenient bridge between
model interpretation and dimensionality reduction.
"""

from sklearn.feature_selection import SelectFromModel

sfm = SelectFromModel(clf, threshold=0.1, prefit=True)
X_select = sfm.transform(X_train_std)
print('Number of selected features:', X_select.shape[1])



# %% Recursive Feature Elimination (RFE)
"""
This example illustrates Recursive Feature Elimination and its cross-validated
extension, RFECV. Features are progressively removed according to the importance
assigned by an estimator, while RFECV additionally uses cross-validation to
determine a suitable number of retained variables.
"""

from sklearn.feature_selection import RFE


estimator = LogisticRegression()

selector = RFE(estimator, n_features_to_select=5)
selector = selector.fit(X_train_std, y_train)


# Recursive Feature Eliminatio Cross-Validationn (RFECV)

from sklearn.feature_selection import RFECV

estimator = LogisticRegression()

selector = RFECV(estimator, min_features_to_select=3, cv=5)
selector = selector.fit(X_train_std, y_train)



# %% Select KBest
"""
This example applies univariate statistical feature selection using SelectKBest.
Each input variable is scored independently with respect to the target, and only
the highest-ranking features are retained, illustrating a computationally
efficient filtering approach.
"""

from sklearn.feature_selection import SelectKBest, chi2

selector = SelectKBest(chi2, k=5)
X_select = selector.fit_transform(X_train, y_train)
print(X_select.shape[1])



# %% Variance Threshold
"""
This example illustrates unsupervised feature selection based exclusively on
feature variability. Variables whose variance falls below a prescribed threshold
are removed, providing a simple way to eliminate constant or nearly constant
features without using target information.
"""

from sklearn.feature_selection import VarianceThreshold

selector = VarianceThreshold(threshold=1.0)
selector = selector.fit(X_train)
