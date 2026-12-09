# -*- coding: utf-8 -*-
"""
This scrtipt shows how to handle data and obtain the feature matrix and the
target vector.

Created on Tue April  28 16:37:14 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# A dataset consists of a collection of instances (or samples), each described
# by a set of features that characterize the observation.

# A common representation is the tabular format, where the data can be conceptually
# divided into two components. The first component is the feature matrix,
# typically denoted by `X`, which contains the input variables.
# The second component is the target array, commonly denoted by `y`.

# Using Pandas, such datasets can be easily loaded into a DataFrame:
import pandas as pd

data = pd.read_csv('../data/iris.csv', header=None)


# Otherwise, we can load it directly from the online repository:
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data'
data = pd.read_csv(url, header=None)

# Once loaded, the feature matrix and target array can be extracted:
X = data.iloc[:, :4].values
y = data.iloc[:, 4].values

print(X.shape)
print(y.shape)
