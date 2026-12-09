# -*- coding: utf-8 -*-
"""
This script show the basic usage of the NumPy library to handle arrays and 
perform simple math operations.

Created on Mon April  27 10:14:37 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# NumPy can be imported as:
import numpy as np


# %% Arrays

# Arrays can be constructed from lists:
v = np.array([4, 3, 2])
A = np.array([[3, 2, 4], [3, 3, 2], [4, 5, 2]])

# An array can be **displayed** by using the `print` function:
print(v)
print(*v)
print(A)

# Attention that `np.zeros(N)` or `np.ones(N)` produces a linear array of shape `(N,)`!
# We provide some useful examples:
a = np.arange(5)
print(a)

b = np.arange(3, 7, 2)
print(b)

c = np.ones((3, 4))
print(c)

d = np.eye(3)
print(d)

e = np.eye(3, 4)
print(e)

f = np.linspace(3, 7, 3)
print(f)

g = np.r_[1:4, 0, 4]
print(g)

h = np.r_[2, 1:7:3j]
print(h)

i = np.concatenate([a, b], axis=0)
print(i)

# The `j` in the penultimate example specifies equally spaced points.


# We provide other useful examples:
a = np.arange(6).reshape(3, 2)
print(a)
print(np.ndim(a))
print(np.size(a))
print(np.shape(a))
print(np.ravel(a))
print(np.transpose(a))

print(a[::-1])

print(np.sum(a))
print(np.sum(a, axis=0))
print(np.sum(a, axis=1))

# Note the use of the `axis` option in the `sum` function (similar for `min` and `max`).


# Many of these functions have an object-oriented equivalent:
print(a.min())
print(a.max())
print(a.T)

# Just like the rest of Python, NumPy operates on object references:
c = a.copy()   # or c = np.copy(a)
print(c)

# In order to be aware of a potential misunderstanding by using the NumPy library, check to the following code:
a = np.ones((3,3))
print(a)
print(np.shape(a))

b = a[:,1]
print(b)
print(np.shape(b))

c = a[1,:]
print(np.shape(c))
print(c)
print(c.T)


# There are a few ways around the problem. Using a slice:
c = a[0:1, :]
print(np.shape(c))

# Explicitly reshaping the array:
c = a[0,:].reshape(1, len(a))
print(np.shape(c))


# %% Basic mathematical operations

# We provide some useful examples:
A = np.arange(6).reshape(3, 2)
B = np.arange(3,9).reshape(3, 2)
C = np.transpose(B)

print(A + B)
print(A - B)
print(A * B)
print(np.dot(A, C))
print(np.matmul(A, C))
print(np.power(A, 2))
print(np.power(2, A))


# The `@` operator acts like matrix multiplication:
print(A @ C)

# Scalar product of two vectors can be computed also as (array are flattened to 
# 1-D arrays if not vectors):
print(np.vdot(A, C))

# Inner and outer products are computes as:
x = np.array([1, 2, 3])
print(np.inner(x, x))
print(np.outer(x, x))

# A useful functio is:
x = np.where(a>2)
print(x)

# while:
x = np.where(a>2, 0, 1)
print(x)

# To chain these conditions together you have to use the bitwise logical operations, so that:
indices = np.where((a[:,0]>3) | (a[:,1]<3))
print(indices)


# To add an extra dimension to an array:
a_1D = np.array([2, 3, 1, 5])
print(a_1D.shape)

a_2D = a_1D[:, np.newaxis]
print(a_2D.shape)


# To remove dimensions with length equal to **one**:
b_1D = np.squeeze(a_2D)
print(b_1D.shape)


# To move axes of an array to new positions:
x = np.zeros((3, 4, 5))
print(np.moveaxis(x, [0, 1, 2], [1, 0, 2]).shape)

# To roll array elements along a given *axis*:
x = np.arange(10)
print(np.roll(x, 2))

x2 = np.reshape(x, (2, 5))
print(np.roll(x2, shift=1, axis=1))


# Python also supports broadcasting:
x = np.array([1, 2, 3]).reshape(3, 1)
print(x + x.T)


# %% Randomness and linear algebra

# We provide some useful examples:
a = np.random.uniform(3, 6, 5)
print(a)

b = np.random.randn(3, 4)
print(b)

c = np.random.randint(5, 9, (3, 3))
print(c)

print(np.linalg.det(c))

d = np.linalg.inv(c)
print(d)

e, f = np.linalg.eig(c)
print(e)
print(f)
