# -*- coding: utf-8 -*-
"""
This script shows the basic functionalities of the Ibis library.

Created on Tue April  28 11:38:12 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# The Ibis library is a high-level Python framework designed for analytical data
# processing, especially when working with large datasets stored in databases or
# distributed systems.

# A typical Ibis workflow consists of three steps:
# 1. connecting to a backend;
# 2. defining expressions (queries);
# 3. executing the query.
# For example:

import ibis

# Connect to a database
con = ibis.duckdb.connect()

# Load a CSV file as a table
t = con.read_csv("../data/sqdata.csv")

# Select rows where age > 30 and keep specific columns
filtered = t[t.age > 30][["name", "age"]]

# Group by a column and compute aggregate statistics
result = t.group_by("city").aggregate(avg_age=t.age.mean(), count=t.count())

# Trigger execution and return a pandas DataFrame
df = result.execute()
print(df.head())


# To perform an end-to-end analytical query:
query = (t.filter(t.price > 100).group_by(t.category).aggregate(total_sales=t.price.sum()))

df = query.execute()
print(df.head())
