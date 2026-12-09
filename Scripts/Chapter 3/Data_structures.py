# -*- coding: utf-8 -*-
"""
This script shows the basic Python syntax for handling main data structures, 
such as lists, tuples, sets, and dictionaries.

Created on Wed April  22 12:17:44 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# %% Lists

# A list is a collection of elements, enclosed in square brackets:
L1 = [0, 3, 2, 'hi']

# Lists of lists:
L2 = [3, 2, [5, 4, 3], [2, 3, 2]]

# Elements are accessed by index. Python indices start at 0:
L2[0]
L2[1]

# However, we have also:
L2[2]
L2[3]


# Nested elements require multiple indices:
L2[3][1]

# Negative indices allow access from the end:
L2[-1]
L2[-2]

# A useful feature is the slice operator:
L2[2:4]

# The slice operator can include a step:
L2[0:4:2]

# A list can be reversed using:
L2[::-1]

# To initialize a list is simple to use:
L1 = [None] * 4
print(L1)

L2 = [3, 1] * 2
print(L2)

L3 = [2] * 5
print(L3)


# The length of a list is evaluated using the `len` command:
len(L2)

# For printing only  the elements of a list, without the brackets:
L = [3, 2, 4, 1]
print(*L)

# Also for lists, the + operator produces the concatenation:
L1 = [3, 2, 4, 1]
L2 = [-2, 0, 5]

L = L1 + L2
print(L)

# Elements can be modified via assignment:
L = [3, 2, 4, [1, -4], -5]

L[1] = 0
print(*L)

L[3:] = [-2, [0, 1]]
print(*L)

L[1:3] = [5, None]
print(*L)


# One or more items can be deleted  by using the `del` keyword:
del L[4]
print(*L)

# It is also possible to add new items at the tail  of a list:
L[len(L):] = [5, 6, 7]
print(*L)

# However, this task can be easily  accomplished by using the `append()` method:
L.append(0)
print(*L)

# To check if an element is inside a list:
L = [3, 2, 4, 1]

2 in L
0 in L


# There are a variety of other functions  that can be applied to lists:
L.sort()
print(L)

# The command itself produces no output. Rather, it modifies the list that can be printed on the prompt.
# We provide other examples:
L = [4, 0, -2, 7, 0, 5]
L.count(0)
L.index(0)
L.extend([1, 2, 3])
print(L)

L.insert(2, 8)
print(L)

L.pop(7)
L.remove(0)
print(L)

L.reverse()
print(L)

max(L)
min(L)
sum(L)


# Because Python is object-oriented, all variable names are simply references to objects:
L1 = [3, 2, 4, 1]
L2 = L1
L2[2] = 10
print(L1)

# The slice operator can partially solve this issue:
L1 = [3, 2, 4, 1]
L2 = L1[:]
L2[2] = 10
print(L1)

# However, the previous trick does not work properly in the case of lists of lists:
L1 = [3, 2, [5, 4, 3], [2, 3, 2]]
L2 = L1[:]
L2[2][1] = 10
print(L1)

# The solution consists in performing a deep copy (instead of a shallow copy):
import copy

L1 = [3, 2, [5, 4, 3], [2, 3, 2]]
L2 = copy.deepcopy(L1)
L2[2][1] = 10
print(L1)



# %% Tuples

# A tuple is an immutable list, defined using round brackets:
T = (0, 3, 'Jan', 'Feb', 'March')

# Tuples support indexing, printing, and length evaluation:
print(T)
print(*T)
len(T)

# Also tuples can be concatenated using the + operator:
T1 = ('Jan', 'Feb', 'Mar')
T2 = ('Apr', 'May', 'Jun')

T = T1 + T2

# Note that a tuple with a single elements needs of an additional comma after the element:
T = (5,)

# A tuple can be initialized  in a single line:
(one, two, three, four) = (1, 2, 3, 4)

# Tuple unpacking is also supported:
a, b = (1, 2)


# Conversion between lists and tuples are possible:
list((1, 2, 3, 4))
tuple([1, 2, 3, 4])

# The `tuple()` and `list()` commands are more general and can be applied to every Python sequence:
list("Hello")



# %% Sets

# A set is an unordered collections of unique items defined by curly brackets:
primes = {2, 3, 5, 7}
odds = {1, 3, 5, 7, 9}

# Common operations include union, intersection, difference, and symmetric difference:
U = primes | odds    # Union
print(U)

I = primes & odds    # Intersection
print(I)

D1 = primes - odds   # Difference (in primes but not in odds)
print(D1)

D2 = primes ^ odds   # Symmetric Difference (only in one set but not in both)
print(D2)

# However, equivalent methods are also available:
U = primes.union(odds)         # Union
print(U)

I = primes.intersection(odds)  # Intersection
print(I)

D = primes.difference(odds)    # Difference
print(D)

# The number of element in a set is always obtained by the `len()` function:
len(primes)
len(odds)


# A set can be initialized by a list or a tuple:
S = set([1, 2, 3, 1, 3, 5])

# Then it is possible to add  or remove items:
S.add(4)
print(S)

S.remove(5)
print(S)


# Finally, we can check if an element is inside a set:
1 in S
5 in S



# %% Dictionaries

# A dictionary stores key-value pairs and it is defined by the curly braces:
months = {'Jan': 31, 'Feb': 28, 'Mar': 31, 'Apr': 30}
months['Feb']

# Also for dictionaries we can use the `print` command:
print(months)
print(*months)

# There are some useful functions on dictionaries:
list(months.keys())
list(months.values())
list(months.items())

# The number of elements in a dictionary is evaluated with the `len()` function,
# while the `in` keyword is used to check if a key is inside the dictionary:
len(months)

'Feb' in months
'Jun' in months

30 in months
28 in months.values()

('Mar', 31) in months.items()


# A dictionary is also suitable for storing sparse matrices:
mat = {(0,0): 3, (0,2): -2, (0,3): 11, (1,1): 9, (2,1): 7}

row = 1; col = 2
if (row, col) in mat:
    element = mat[(row, col)]
else:
	element = 0

print(element)




# %% Files

# Files are opened by using the `open` function:
file = open('../data/myfile.txt', 'a')   # Open a file
file.write("Hello world!\n")             # Write something
file.close()                             # Close the file


# In order to avoid to close manually the file, we can resort to a  context manager interface:
with open('../data/myfile.txt', 'a') as file:
    file.write("Hello world!\n")


with open('../data/myfile.txt', 'r') as file:
    line = file.readline()
    print(line)
