# -*- coding: utf-8 -*-
"""
This script shows common and useful file formats to save and distribute data 
and models.
Several other formats are commonly used for storing and exchanging data.

Created on Tue April  28 17:16:02 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""


# Loading some data
import pandas as pd

data = pd.read_csv('../data/iris.csv', header=None)

X = data.iloc[:, :4].values
y = data.iloc[:, 4].values



# %% Saving generic data
# For reproducibility, it is good practice to persist data on disk.
# For example, using `pickle`:
import pickle

filename = '../data/my_file.sav'
pickle.dump(data, open(filename, 'wb'))

# Then we can load the data and use it:
data = pickle.load(open(filename, 'rb'))
# y_pred = model.predict(data)   # E.g., using a model on loaded data

# Although any file extension can be used, `*.pickle` or `*.pkl` are commonly adopted.


# A similar workflow can be implemented using `joblib`:
import joblib

filename = "../data/my_file.joblib"

# Save data
joblib.dump(data, filename)

# Load data
data = joblib.load(filename)



# %% Saving preprocessed data

# For saving and loading NumPy arrays:
import numpy as np

np.save('../data/features.npy', X)
np.save('../data/labels.npy', y)

feats  = np.load('../data/features.npy', allow_pickle=True)
labels = np.load('../data/labels.npy', allow_pickle=True)

# Similarly, for multiple arrays:
np.savez('../data/my_data.npz', X=X, y=y)

data = np.load('../data/my_data.npz', allow_pickle=True)
feats  = data['X']
labels = data['y']

# We can use the context manager:
with np.load('../data/my_data.npz') as data:
    X = data['X']



# %% The HDF5 file format

# We can also use the Hierarchical Data Format (HDF5):
import h5py

# Saving data in a HDF5 file
h5f = h5py.File('../data/my_data.h5', 'w')
h5f.create_dataset('X', data=X)
h5f.close()

# Loading data from a HDF5 file
h5f = h5py.File('../data/my_data.h5','r')
feats = h5f['X'][:]
h5f.close()

# Remember that we need to explicitly close a HDF5 file.



# %% The JSON file format

# We can use the JavaScript Object Notation (JSON):
import json

# Data
my_dictionary = {'Name': 'Michele', 'Surname': 'Scarpiniti', 'age': 22}

# Serializing json
json_object = json.dumps(my_dictionary)

# Writing to JSON file
with open("../data/data.json", "w") as outfile:
    outfile.write(json_object)

# and viceversa it can be deserialized:

# Open and read the JSON file
with open("../data/data.json", "r") as infile:
    data = json.load(infile)

# Deserializing json
my_dictionary = json.dumps(data)
print(my_dictionary)



# %% The XML file format

# Finally, we can use the eXtensible Markup Language (XML) format, which
# requires an external package, such as the BeautifulSoup:
from bs4 import BeautifulSoup

# Reading the data inside the xml
with open("../data/note.xml", "r") as infile:
    data = infile.read()

# Extracting data
Bs_data = BeautifulSoup(data, "xml")
print(Bs_data)
# The `prettify()` function convert the BeautifulSoup object to a string.
