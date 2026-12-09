# -*- coding: utf-8 -*-
"""
This script shows the main plots for Exploratory data analysis (EDA) done by
using the Seaborn library. It implements all the examples discussed in Chapter 7
of the book.

Created on Sat May  9 11:05:10 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""



"""
Exploratory data analysis (EDA) can be performed using the Pandas library
"""

import pandas as pd

file_name = '../data/titanic.csv'
df = pd.read_csv(file_name)
df

# Recall that the Pandas `shape` attribute returns a tuple containing the number
# of rows and column
df.shape

# Pandas also provides convenient methods for computing summary statistics
df.iloc[:, [2, 9]].describe()


# %% A more advanced tool for exploratory data analysis is Seaborn
"""
Exploratory data analysis (EDA) is normally performed using the Seaborn library,
a more advanced tool.
"""

import seaborn as sns

# Several example **datasets** are included within the library
df1 = sns.load_dataset("iris")
df2 = sns.load_dataset("titanic")
df3 = sns.load_dataset("penguins")
df4 = sns.load_dataset("tips")

# The names of available datasets can be retrieved using:
print(sns.get_dataset_names())


# Seaborn provides five predefined themes that control the overall appearance of plots:
sns.set_style("whitegrid")

# Seaborn allows customization of color palettes
sns.set_palette("colorblind")


# Seaborn returns DataFrame objects. Therefore, tehy are used as in Pandas:
df2.shape
df2.head()
df2.iloc[:, [2, 9]].describe()


# %% Seaborn offers a rich collection of statistical graphics.

# Relational plots
# A scatterplot displays the relationship between two numerical variables by plotting individual data points
sns.scatterplot(x='age', y='fare', data=df2)

# Many Seaborn functions support the `hue` parameter, which enables grouping of data points using different colors:
sns.scatterplot(x='age', y='fare', data=df2, hue='sex')


# A lineplot connects data points with lines:
sns.lineplot(x='age', y='fare', data=df2)
sns.lineplot(x='age', y='fare', data=df2, hue='sex')


# The relplot function provides a more flexible, *figure-level* interface for relational plots:
sns.relplot(x='age', y='fare', hue='sex', data=df2, kind='line')



# Regression plots
# The regplot function displays both the data points and the fitted linear regression model:
sns.regplot(x="total_bill", y="tip", data=df4)

# The optional `logx` parameter fits a regression model to a logarithmic form:
sns.regplot(x="total_bill", y="tip", data=df4, logx=True)


# The residplot function computes a regression of y on x (linear by default) and displays the residuals:
sns.residplot(x="total_bill", y="tip", data=df4)


# The figure-level function lmplot supports the `hue` parameter:
sns.lmplot(x="total_bill", y="tip", hue='sex', data=df4)



# Distribution plots
# A histogram provides a discrete approximation of the probability density function (PDF):
sns.histplot(data=df1, x='sepal_length')

# The histogram can be evaluated and displayed also in Matplotlib
import matplotlib.pyplot as plt

sns.histplot(df2[df2['survived']==1].fare,label='Survived')
sns.histplot(df2[df2['survived']==0].fare,label='Died')
plt.legend()

sns.histplot(data=df4, x="tip", hue='sex')
sns.histplot(data=df4, x="tip", hue='sex', multiple='stack')


# A smoother estimation of the probability density function can be obtained by using the **Parzen Window** method:
sns.kdeplot(data=df4, x="total_bill", hue="time")
sns.kdeplot(data=df4, x="total_bill", hue="time", fill=True)


# The empirical cumulative distribution function (EDF) can be visualized by:
sns.ecdfplot(data=df3, x="bill_length_mm", hue="species")


# The rugplot function adds small ticks along the x and y axes to indicate the position of individual observations:
sns.scatterplot(data=df4, x="total_bill", y="tip")
sns.rugplot(data=df4, x="total_bill", y="tip")


# The figure-level function displot provides a unified interface for distribution plots:
sns.displot(data=df4, x="total_bill", hue="time", kind='kde')



# Multi-plot grids
# The `pairplot` function visualizes pairwise relationships between variables:
sns.pairplot(df1, hue="species")


# The `jointplot` function shows the relationship between two variablesto along with their *marginal distributions*:
sns.jointplot(data=df1, x="sepal_length", y="sepal_width", hue="species")

# A more general object is the **FacetGrid** class that provides a flexible way to create multi-panel plots:
g = sns.FacetGrid(df4, col="time",  row="sex")
g.map(sns.scatterplot, "total_bill", "tip")



# Categorical plots
# A countplot displays the number of observations in each category using bars:
sns.countplot(data=df2, x="class", hue="survived")

# A barplot shows aggregate statistics along with confidence intervals:
sns.barplot(data=df2, x="class", y="fare", hue="survived")

# A pointplot provides a similar visualization using points and error bars:
sns.pointplot(data=df3, x="island", y="body_mass_g", hue="sex")

# A boxplot summarizes the distribution using quartiles and highlights outliers:
sns.boxplot(data=df1)
sns.boxplot(x=df2["age"])

# We can also explicitly specify the x and y-axis, or coloring the box according to another feature:
df2['pclass'] = df2.pclass.astype(str)
sns.boxplot(data=df2, x="age", y="pclass")
sns.boxplot(data=df2, x="age", y="pclass", hue="survived")

# An enhanced version of the boxplot for larger datasets:
sns.boxenplot(data=df2['age'])


# A violin plot combines a boxplot with a kernel density estimate:
sns.violinplot(data=df2, x="age", y="pclass")
sns.violinplot(data=df2, x="age", y="pclass", hue="survived")


# The stripplot and swarmplot display individual data points:
sns.stripplot(data=df4, x="total_bill", y="day", hue="sex")
sns.swarmplot(data=df4, x="total_bill", y="day", hue="sex")



# Matrix plots
# A heatmap represents values through color encoding and is often used to display correlation matrices:
import numpy as np

X = df1.iloc[:,:4].values
cm = np.corrcoef(X.T)   # From NumPy

sns.heatmap(cm, annot=True, fmt=".2f")

# The clustermap extends the heatmap by applying hierarchical clustering:
sns.clustermap(X)



# Multidimensional data plots
# The RadViz plot projects multidimensional data onto a two-dimensional space, by showing each data sample on a circle:
from pandas.plotting import radviz

#radviz(df2, "survived")

X = df2.copy()
X = df2[["survived", "pclass", "age", "sibsp", "parch", "fare"]]
X['pclass'] = X.pclass.astype(int)

radviz(X, "survived")


# The parallel coordinates plot represents each observation as a line across parallel axes:
from pandas.plotting import parallel_coordinates

parallel_coordinates(X[:10], "survived")
