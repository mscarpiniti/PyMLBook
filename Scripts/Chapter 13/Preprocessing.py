# -*- coding: utf-8 -*-
"""
This script shows main preprocessing technique using the Scikit-learn library.

Created on Wed Jul 29 17:00:37 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import numpy as np


# %% Data imputation
"""This example illustrates basic missing-data treatment using SimpleImputer.
Missing values are replaced with a statistic estimated from the available
training observations, showing how imputation can be incorporated as a
reproducible preprocessing transformation.
"""

from sklearn.impute import SimpleImputer

X = [[1, 2, np.nan], [3, 4, 3], [np.nan, 6, 5], [8, 8, 7]]

imp_mean = SimpleImputer(strategy='mean')
X_impm = imp_mean.fit_transform(X)
print(X_impm)


"""
This example applies KNNImputer to estimate missing values from neighboring
observations with similar feature patterns. The method illustrates how
relationships among multiple variables can be exploited during imputation, while
also emphasizing the role of feature scale in distance-based preprocessing.
"""

from sklearn.impute import KNNImputer

X = [[1, 2, np.nan], [3, 4, 3], [np.nan, 6, 5], [8, 8, 7]]

imp_knn = KNNImputer(n_neighbors=2)
X_impk = imp_knn.fit_transform(X)
print(X_impk)



# %% Handling categorical data


# Label encoder
"""
This example illustrates the numerical encoding of categorical class labels
using LabelEncoder. String or symbolic target values are converted into integer
labels while preserving the possibility of recovering the original class names
through the inverse transformation.
"""

from sklearn.preprocessing import LabelEncoder

y = ['M', 'F', 'F', 'M', 'F', 'M', 'M']

le = LabelEncoder()
y_enc = le.fit_transform(y)

list(le.classes_)

list(le.inverse_transform([0, 0, 1, 0, 1]))



# Ordinal encoder
"""
This example illustrates the encoding of categorical variables for which a
meaningful order exists among the categories. OrdinalEncoder maps each category
to a numerical value according to an explicitly specified semantic ordering,
avoiding arbitrary relationships introduced by automatic coding.
"""

from sklearn.preprocessing import OrdinalEncoder

X = [['M'],['S'],['XL'],['L'],['S'],['S'],['M'],['L'],['XL'],['L']]

oe = OrdinalEncoder()
X_enc = oe.fit_transform(X)

list(oe.categories_)

list(oe.inverse_transform([[2], [0], [1], [0], [3]]))


# Ordinal encoder in Pandas

import pandas as pd

df = pd.DataFrame([['green', 'M', 10.1, 'class2'],
                    ['red', 'L', 13.5, 'class1'],
                    ['blue', 'XL', 15.3, 'class2'],
                    ['red', 'S', 8.4, 'class1']])
df.columns = ['color', 'size', 'price', 'classlabel']

size_mapping = {'XL': 4, 'L': 3, 'M': 2, 'S': 1}

df['size'] = df['size'].map(size_mapping)
df



# One-hot-encoding
"""
This example illustrates the representation of nominal categorical variables
using one-hot encoding. Each category is mapped to a separate binary feature,
avoiding the artificial numerical ordering that would result from assigning
arbitrary integer values to unordered categories.
"""

from sklearn.preprocessing import OneHotEncoder

ohe = OneHotEncoder()
X_enc = ohe.fit_transform(X).toarray()

print(X_enc)


# One-hot-encoding in Pandas

df = pd.get_dummies(df[['price', 'color', 'size']])
df


# Label binarizer

from sklearn.preprocessing import LabelBinarizer

x = [1, 2, 6, 4, 2]
lb = LabelBinarizer()
y = lb.fit_transform(x)

from sklearn.preprocessing import MultiLabelBinarizer

X = [[1, 2], [6, 1], [4, 2]]
mlb = MultiLabelBinarizer()
Y = mlb.fit_transform(X)


# Data binarizer

from sklearn.preprocessing import Binarizer

bi = Binarizer(threshold=3.0)
y  = bi.fit_transform(X)


# K bins binarizer
"""
This example uses KBinsDiscretizer to convert a continuous variable into a finite
number of intervals. The experiment illustrates how discretization changes the
representation of a feature and how the number of bins and binning strategy
determine the amount of information retained.
"""
from sklearn.preprocessing import KBinsDiscretizer

kbd = KBinsDiscretizer(n_bins=3, encode='ordinal', strategy='uniform')
y  = kbd.fit_transform(X)



# %% Normalization and standardization

ex = np.array([0, 1, 2, 3, 4, 5])
ex_norm = (ex - ex.min())/(ex.max() - ex.min())
print(ex_norm)


# Min-max scaler
"""
This example illustrates min--max normalization using MinMaxScaler.
Each numerical feature is linearly mapped to a prescribed interval using minimum
and maximum values estimated from the training data, and the same transformation
is subsequently applied to unseen observations.
"""
from sklearn.preprocessing import MinMaxScaler

mms = MinMaxScaler()
mms.fit(ex[:,np.newaxis])  # Require 2nd dimension
ex_norm = mms.transform(ex[:,np.newaxis])
# ex_norm = mms.fit_transform(ex[:,np.newaxis])  # Require 2nd dimension



# Standard scaler
"""
This example applies StandardScaler to center numerical features and scale them
according to their standard deviations. Standardization places variables measured
on different scales into a comparable representation and is particularly important
for distance-based, regularized, and variance-based methods.
"""

from sklearn.preprocessing import StandardScaler

stdsc = StandardScaler()
ex_std = stdsc.fit_transform(ex[:,np.newaxis])



# Robust scaler
"""
This example illustrates robust feature scaling in the presence of outliers.
RobustScaler uses the median and quantile-based measures of dispersion instead
of the mean and standard deviation, reducing the influence of extreme
observations on the transformed data.
"""

from sklearn.preprocessing import RobustScaler

rsc = RobustScaler()
ex_norm = rsc.fit_transform(ex[:,np.newaxis])
