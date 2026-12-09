# -*- coding: utf-8 -*-
"""
This script shows the basic Python syntax for handling variables.

Created on Wed April  22 10:25:34 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# %% Variables

# For creating **variables** in Python
a = 3
b = 4.2
C = -1.5

# and then perform simple calculations:
b + 2
a/2

# To dinamycally change the data type:
a = 3      # It is an integer
a = 'pq'   # It is a string
a = 5.4    # It is a float

# The type of a variable can be checked by:
type(a)
type(b)


# The semicolon can be used to make multiple assignments in a single line:
a = 3.1; b = 5.4; c = -0.4

# To display  a variable in the prompt, use `print` function:
print(a)



# %% Assigments

# Assignment is performed by the `=` symbol:
a = b + c

# It is also possible to make **multiple**  assignments in a single line:
a, b = 1.3, 4.6

print(a)
print(b)

# This is very helpful to swap  two variables:
a, b = b, a

# When dealing with very large or very small values, we can use the so called scientific notation employing the `e` symbol:
a1 = 2e3
a2 = 3.47e+21  # The + symbol is optional
a3 = 7.21e-9



# %% Casting

# In some situations it is necessary to convert  values between different types:
int(2.8)
int("3")
float(5)
float("4.3")
str(5)
str(3.2)



# %% Mathematical functions

# Python provide different **built-in** mathematical functions:
abs(-3.8)
divmod(10, 3)
max(-3.2, 5, 4.1)
min(-3.2, 5, 4.1)
pow(4, 3)
round(8.425, 1)


# For more advanced functions, it is necessary to import the `math` module:
import math

# Now we can use all the **23**  functions contained in the module:
math.sqrt(16)
math.log10(100)
math.sin(math.pi/2)



# %% Complex numbers

# Python supports complex numbers:
z = 3 + 2j
(1 + 2j)*(3 + 4j)

# Otherwise, we can use the `complex()` function:
z = complex(3, 2)

# The real and imaginary parts can be retrieved as:
z.real
z.imag

# For mathematical functions with complex numbers, use the complex-valued version of the `math` module:
import cmath

# For example, if we need to compute the phase of a complex number z, we can use:
z = complex(3, 2)
p = cmath.phase(z)
print(p)
# which is equivalent to $ \pi/4 $.



# %% None value

# Python defines a special value `None` to represent the absence of a value:
x = None
print(x)

# However, in **comparisons** it is considered as `False`:
if x:
    print('True')
else:
    print('False')



# %% Strings

# Strings are defined by using single or double quotes (`'` or `"` ):
a = "hello"

# For strings, the `+` operator performs concatenation:
'c' + 'd'

# The use of the double quotes avoid the backslash for using the apostrophe:
x = "Don't need a backslash"
x = 'Can\'t get by without a backslash'


# User input

# The `input()` function reads user input:
name = input("What is your name? ")
print(name)

# Numeric input must be explicitly converted:
age = int(input("How old are you? "))
print(age)
