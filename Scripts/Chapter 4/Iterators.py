# -*- coding: utf-8 -*-
"""
This script shows the basic usage of iteretors, comprhension, and generators.

Created on Thu April  23 11:05:47 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# Often we need to iterate not only the values in an array, but also keep track of the index. This could be done as:
L = [2, 4, 6, 8]

for i in range(len(L)):
    print(i, L[i])

# However, Python provides a **clearer** syntax:
for i, val in enumerate(L):
    print(i, val)


# To iterate over multiple sequences simultaneously:
L = [2, 4, 6, 8, 10]
R = [3, 6, 9, 12, 15]

for lval, rval in zip(L, R):
    print(lval, rval)


# List comprehension provide a concise and readable way to build lists. Instead of:
L = []

for n in range(10):
    L.append(n ** 2)

print(L)

# we can simply write the list comprehension:
L = [n ** 2 for n in range(10)]
print(L)


# For multiple variables:
[(i, j) for i in range(2) for j in range(3)]


# The iteration can be further controlled by adding a conditional expression:
[val for val in range(20) if val % 3 > 0]

# or:
[val if val % 2 else -val for val in range(20) if val % 3]

# We can easily produce a dictionary with comprehension:
{n: n**2 for n in range(6)}

# Similarly, comprehension can be used to generate a set:
{n**2 for n in range(12)}

# Recall that a set contains only unique elements:
{a % 3 for a in range(1000)}



# %% Generators

# A generator expression is essentially a list comprehension in which elements are generated lazily:
(n**2 for n in range(12))

# This does not immediately produce the values, but rather an iterable object:
G = (n**2 for n in range(12))
list(G)

# However, generators can only be iterated once:
G = (n**2 for n in range(12))
list(G)

list(G)


# This can be very useful because it means iteration can be stopped and started:
G = (n**2 for n in range(12))

for n in G:
    print(n, end=' ')
    if n > 30: break

print("\nDoing something in between ...")

for n in G:
    print(n, end=' ')

