# -*- coding: utf-8 -*-
"""
This script shows the basic Python syntax for defining new functions, including
also the decorators.
The anonymous functions, map and filter commands are also described.

Created on Thu April  23 11:55:12 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# %% Functions

# A new function can be defined with the following syntax:
# As an example, it is provided a function that computes the hypotenuse of a triangle given the other two legs (a and b):
def pythagoras(a, b):
    """ Computes the hypotenuse of two arguments """
    c = (a**2 + b**2) ** 0.5   # 0.5 is the square root

    return c


# When you make functions you can allow for default values:
# Functions can be naturally extended when *more than one* output variables:
def rectangle(w, h=10):
    """ Computes the surface and perimeter given two sides """
    s = w * h
    p = 2*(w + h)

    return s, p

# which will be used as:
width = 20
height = 8
A, P = rectangle(width, height)
print("Surface =", A, "-- Perimeter =", P)


# Global variables must be explicitly declared:
# Caution is required when working with mutable objects (side effect):
def myfun(n, list1, list2):
    list1.append(3)  # Modifies the list1
    list2 = [7, 8, 9]
    n = n + 1

x, y, z = 5, [1, 2], [4, 5]
myfun(x, y, z)
x, y, z


# When a function parameter is preceded by a single asterisk (*), it collects
# additional positional arguments into a tuple:
def myfun(a, b, *c):
    S = (a + sum(list(c)))/b
    return S

myfun(2, 1, 4, 5, 6)

# Similarly, using a double asterisk (**) allows the function to accept an arbitrary
# number of keyword arguments, which are stored in a dictionary:
def myfun2(x, y, **other):
    print("x: {0}, y: {1}, keys in 'other': {2}".format(x, y, list(other.keys())))

myfun2(2, 1, foo=4, bar=5)



# %% The decorator

# Python decorators allow functions to be wrapped by other functions:
def decorator(func):
    def wrapper():
        print("Before.")
        func()
        print("After.")
    return wrapper

@decorator
def say_hello():
    print("Hello!")

# This is a *syntactic sugar*:


# %% Anonymous functions, map and filter

# Anonymous functions can be defined as:
f = lambda x : x**3 + 7
f(7)

add = lambda x, y: x + y
add(1, 2)

# For example:
L = [3, 2, 4, 1]
fun = lambda x : x**3 + 7
L2 = map(fun, L)
print(*L2)    # or list(L2)


# Another utility is the `filter` command:
L = [3, 2, 4, 1]
cond = lambda x : x>=3
L2 = filter(cond, L)
print(*L2)    # or list(L2)


# A generator function produces a sequence of values:
def gen():
    for n in range(12):
	    yield n ** 2

G = gen()
print(*G)




# %% Exceptions

# Like other modern languages, Python provides mechanisms for handling exceptions:

# Exceptions can also be raised explicitly using:
x = (1, 2, 3)

assert len(x) > 5, "len(x) not > 5"
