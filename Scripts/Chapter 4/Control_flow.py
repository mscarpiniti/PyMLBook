# -*- coding: utf-8 -*-
"""
This script shows the basic Python syntax for handling the control flow.
Specifically, it shows the if statement, and the for and while loops.

Created on Thu April  23 10:12:11 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# %% Selection

# The `if` statement syntax is:
# We provide a simple example of the `if` statement used for a comparison of integer numbers:
a = 200
b = 33

if b > a:
    print("b is greater than a")
elif a == b:
    print("a and b are equal")
else:
    print("a is greater than b")



# %% Loops

# The most common loop is the `for` loop:

# There is one very useful command that produces a range output that can be used in the loop:
list(range(4))

# It can also take 2 or 3 arguments in the form:
list(range(5,-3,-2))

# We provide a simple example in which the `for` loop is used to evaluate the sum of the first 100 integer numbers:
S = 0

for k in range(101):
    S = S+k

print(S)


# The second type of loop is the `while` loop:
# We provide a simple example in which the `while` loop is used to evaluate again the sum of the first 100 integer numbers:
S = 0
k = 1

while k < 101:
    S = S+k
    k = k+1

print(S)


# Next code show the use of `break` command:
S = 0
k = 1

while 1:
    S = S+k
    k = k+1
    if k > 100:
        print('End!')
        break

print(S)


# Next code show the use of `continue` command to exclude 50 from the sum:
S = 0
k = 1

while k < 101:
    if k == 50:
        k = k+1
        continue
    S = S+k
    k = k+1

print(S)
