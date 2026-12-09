# -*- coding: utf-8 -*-
"""
This script shows the basic functionalities of the Pandas library, by introducing
the Series and DataFrame objects, and their main data manipulation techniques,
including pltotting and missing data handling.

Created on Tue April  28 09:52:17 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# Pandas is imported as:
import pandas as pd
import numpy as np


# Data types and basic operations

# %% Pandas Series

# A Pandas Series is a one-dimensional array of indexed data. It can be created
# from a list or array as follows:
data = pd.Series([0.25, 0.5, 0.75, 1.0])
print(data)

# The values are simply a familiar NumPy array:
print(data.values)

# The index is an array-like object of type `pd.Index`:
print(data.index)

# Like with a NumPy array, data can be accessed using standard indexing and slicing:
print(data[1])
print(data[1:3])

# Note that the slice operation slices also the index.


# A general way to construct a Series is:
index = range(4)
s = pd.Series(data, index=index)
print(s)
# where the index defines the labels of the data:


s = pd.Series(np.random.randn(5), index=['a', 'b', 'c', 'd', 'e'])
print(s)


# Series elements can be accessed via their labels:
print(s['b'])

# Series can be created from a dictionary:
d = {'b': 1, 'a': 0, 'c': 2}
print(pd.Series(d))

# Missing entries are filled with `NaN`:
print(pd.Series(d, index=['b', 'c', 'd', 'a']))

# Pandas supports two main indexing approaches (indexers):
# 1. `loc`, which uses the explicit indexing (label-based):
print(s.loc['b'])

# 2. `iloc`, which uses the implicit indexing (position-based):
print(s.iloc[1])



# %% Pandas DataFrame
#
# DataFrame is a 2-dimensional labeled data structure with columns that may have
# different types. A DataFrame can be constructed from Series, by constructing a
# dictionary of Series:
d1 = pd.Series([1., 2., 3.], index=['a', 'b', 'c'])
d2 = pd.Series([1., 2., 3., 4.], index=['a', 'b', 'c', 'd'])
d3 = pd.Series([1., 2., 4.], index=['a', 'b', 'd'])

d = {'one': d1, 'two': d2, 'three': d3}
df = pd.DataFrame(d)
print(df)

# A DataFrame can be also constructed from a two-dimensional NumPy array:
data = np.random.rand(3, 2)
df2 = pd.DataFrame(data, columns=['One', 'Two'], index=['a', 'b', 'c'])
print(df2)

# The index, column names, and data can be accessed as follows:
print(df2.index)
print(df2.columns)
print(df2.values)

# Columns can be accessed by name:
print(df['two'])

# This is equivalent also to:
print(df.two)

# Rows can be accessed via slicing (of indices or labels):
print(df[1:3])  # or df['b':'c']

# Attention! While indexing refers to columns, slicing refers to rows.

# This is more evident if both indexes and columns names are numbers:
data = np.random.rand(3, 2)
df3 = pd.DataFrame(data)
print(df3)

print(df3[1])
print(df3[1:2])


# Also for a DataFrame we can use an explicit or by an implicit indexing:
# 1. `loc`, which uses the explicit indexing (label-based):
print(df.loc[['a', 'b']])

# 2. `iloc`, which uses the implicit indexing (position-based):
print(df.iloc[[1, 2]])

# 3. `iat`, which accesses a single value for a row/column pair by integer
# position (fast scalar access):
print(df.iat[1, 2])

# 4. `at`, which accesses a single value for a row/column pair by labels:
print(df.at['b', 'three'])


# Finally, `loc` and `iloc` can be used also to extract some sub-sets of data:
print(df.loc[:'b',:'two'])
print(df.iloc[:3,:2])


# Values can also be modified using these indexers:
df.iloc[0, 1] = 5
print(df)


# To inspect data from Series or DataFrame objects:
long_series = pd.Series(np.random.randn(1000))
print(long_series.head())
print(long_series.tail(3))


# Given the following DataFrame object:
index = pd.date_range('1/1/2000', periods=8)
df = pd.DataFrame(np.random.randn(8, 3), index=index, columns=['A', 'B', 'C'])
print(df)

# metadata can be accessed and modified easily:
print(df[:2])

df.columns = [x.lower() for x in df.columns]
print(df[:5])


# To convert a Series to a NumPy array:
s = pd.Series(np.random.randn(5), index=['a', 'b', 'c', 'd', 'e'])
print(s.to_numpy())
print(np.asarray(s))

# Pandas supports element-wise operations with automatic alignment:
df = pd.DataFrame({
    'one': pd.Series(np.random.randn(3), index=['a', 'b', 'c']),
    'two': pd.Series(np.random.randn(4), index=['a', 'b', 'c', 'd']),
    'three': pd.Series(np.random.randn(3), index=['b', 'c', 'd'])})

row = df.iloc[1]
column = df['two']

print(df.sub(row, axis='columns'))
print(df.sub(column, axis='index'))


# Iteration behavior depends on the object type. For example:
df = pd.DataFrame({'col1': np.random.randn(3), 'col2': np.random.randn(3)}, index=['a', 'b', 'c'])
for col in df:
    print(col)



# %% Basic data manipulations

# Reading and writing data
# To load the titanic passenger data, available as a CSV file:
titanic = pd.read_csv("../data/titanic.csv")

# The equivalent read function for Excel data:
titanic = pd.read_excel('../data/titanic.xlsx', sheet_name='passengers')
# The `header=None` option prevents Pandas from interpreting the first row as column names.

# To write data to CSV file:
titanic.to_csv('../data/titanic_new.csv', index=False)

# Similarly, to write data to Excel file:
titanic.to_excel('../data/titanic_new.xlsx', sheet_name='passengers', index=False)
# The option `index=False` ensures that row indices are not written to the output file.



# Select a subset of a DataFrame

# To select a single column, use square brackets `[ ]` with the column name or
# the list of column names:
titanic = pd.read_csv("../data/titanic.csv")

ages = titanic["Age"]
print(ages)

age_sex = titanic[["Age", "Sex"]]
print(age_sex)

# To select rows based on a conditional expression:
above_35 = titanic[titanic["Age"] > 35]
class_23 = titanic[(titanic["Pclass"] == 2) | (titanic["Pclass"] == 3)]


# Logical operators can be used:
adult_names = titanic.loc[titanic["Age"] > 35, "Name"]
some_passengers = titanic.iloc[9:25, 2:5]
titanic.iloc[0:3, 3] = "anonymous"


# Deleting some rows or columns

# To delete a row or a column (or both) from a DataFrame:
# Removing two specified columns
new_df1 = titanic.drop(['Age', 'Sex'], axis=1)

# Removing two specified rows
new_df2 = titanic.drop([0, 1], axis=0)

# Removing both a row and a column
new_df3 = titanic.drop(index=20, columns='Sex')



# Creating new columns derived from existing columns

# To create new column by performing mathematical operation between other columns
# or by renaming the columns:
table = pd.read_csv("../data/mydata.csv")
table["col4"] = table["col1"] * 1.882
table["col5"] = table["col2"] / table["col3"]

table_new = table.rename(
  columns={"col1": "BETR801",
           "col2": "FR04014",
           "col3": "Roma"})

print(table_new)



# Evaluating summary statistics

# One powerful characteristics is the ability of evaluating aggregating statistics:
titanic = pd.read_csv("../data/titanic.csv")

print(titanic["Age"].mean())
print(titanic[["Age", "Fare"]].median())
print(titanic.agg({'Age': ['min', 'max', 'median', 'skew'],
            'Fare': ['min', 'max', 'median', 'mean']}))

print(titanic[["Sex", "Age"]].groupby("Sex").mean())
print(titanic["Pclass"].value_counts())
# The `groupby` operation allows to make aggregation conditionally on some label
# or index.

# The aggregating statistic can be calculated for multiple columns:
print(titanic[["Age", "Fare"]].describe())



# Sorting and reshaping

# To sort values in a DataFrame:
print(titanic.sort_values(by="Age"))
print(titanic.sort_values(by=['Pclass', 'Age'], ascending=False))

table_subset = titanic.sort_index().groupby(["Pclass"])
print(table_subset.head(3))


# Combining data from multiple tables

# To combine two tables with a similar structure in a single table along rows:
no2_data = pd.read_csv("../data/air_quality_no2_long.csv")
pm25_data = pd.read_csv("../data/air_quality_pm25_long.csv")

air_quality = pd.concat([pm25_data, no2_data], axis=0)
print(air_quality)

# or along columns:
air_quality = pd.concat([pm25_data, no2_data], axis=1)
print(air_quality.head())



# %% Plotting

# Pandas includes built-in plotting functionality:
titanic['Age'].plot()
titanic['Fare'].plot(kind='line')
titanic['Pclass'].plot(kind='bar')
titanic['Survived'].plot(kind='hist')
titanic.plot(x='Pclass',y='Fare',kind='scatter')


# Manipulating textual data

# Pandas provide some useful functions to manipulate text.

# For example, to make all characters lowercase
titanic = pd.read_csv("../data/titanic.csv")
print(titanic["Name"].str.lower())

# or to extract the part before the comma and create a new column:
titanic["Surname"] = titanic["Name"].str.split(",").str.get(0)
print(titanic["Surname"])


# To extract data that contains a specific word:
idx = titanic["Name"].str.contains("Countess")
passengers = titanic[idx]
print(passengers)


# It is possible to replace some words with others:
titanic["Sex_short"] = titanic["Sex"].replace({"male": "M", "female": "F"})
print(titanic["Sex_short"])



# %% Handling missing data

# Missing data can be represented by `None`:
import numpy as np

v1 = np.array([1, None, 3, 4])
print(v1)

# or by `NaN` (acronym for Not a Number):
v2 = np.array([1, np.nan, 3, 4])
print(v2)

# Missing data in Pandas is typically represented by `NaN` and `None`:
v3 = pd.Series([1, np.nan, 2, None])
print(v3)


# There are several useful methods for detecting, removing, and replacing null values in Pandas data structures:
# - `isnull()`: generate a Boolean mask indicating missing values
# - `notnull()`: opposite of `isnull()`
# - `dropna()`: return a filtered version of the data
# - `fillna()`: return a copy of the data with missing values filled or imputed
# For example:
data = pd.Series([1, np.nan, 2, None, 3], index=list('abcde'))

data_new = data.fillna(0)
print(data_new)


# For counting the number of missing values in a DataFrame:
N = titanic.isnull().sum().sum()
print(N)

# Hence, we can remove rows or the columns containing missing values:
titanic1 = titanic.dropna()
print(titanic1.head())

titanic2 = titanic.dropna(axis='columns')
print(titanic2.head())
