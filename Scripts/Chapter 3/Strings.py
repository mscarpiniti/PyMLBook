# -*- coding: utf-8 -*-
"""
This script shows the basic Python syntax for handling strings and their 
formatting options.


Created on Wed April  22 15:52:16 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# %% String manipulation

# Strings are sequences of characters:
x = "Goodbye!"
x[1]
x[2:5]
x[:-1]
len(x)

x + " Bob"
5 * "b"


# Special characters are included using escape sequences:
print("Some words followed by a tab \t and a new line\n")

# It is also possible to use any **ASCII** or **Unicode** character:
'\176'
'\x7E'
'\u007E'


# Casting is also possible:
str(123.54)
float('54.32')
int('103')


# To check if a string is composed by numbers or characters:
x = '125'
x.isdigit()
x.isalpha()

# Python offers many methods working on strings:
x = "FIRST"
x.lower()

y = "second"
y.upper()

z = "this is a simple sentence"
z.title()

# To check if a string is composed of uppercase or lowercase characters:
x = 'THIRD'
x.isupper()
x.islower()


# To remove blank spaces:
x = "    a sentence   with some blank   spaces      "
x.strip()

x.lstrip()

x.rstrip()


# To split a string at blank spaces:
x = "This is a simple sentence"
x.split()

# To split a string at specific occurrences of desired characters or sequence of characters:
x = "Beekeeper"
x.split("ee")

# For concatenating strings:
" ".join(["Words", "separated", "by", "spaces"])
"".join(["Words", "separated", "by", "nothing"])
"::".join(["Words", "separated", "by", "two", "colons"])

# To replace all the occurrences of a sub-string with a new one:
x = "Beekeeper"
x.replace("ee", "+++")


# To find occurrences in strings:
x = "Beekeeper"
x.find("ee")
x.rfind("ee")
x.find('pro')


# To check if a string begins or ends with a specific sub-string:
x.startswith("Beel")
x.endswith("per")

# The number of occurrences of a character or a sub-string is:
x.count("ee")


# Finally, the `repr()` function returns a printable representation of an object in Python:
L = [1, 2, 3]
repr(L)

months = {'Jan':31, 'Feb':28, 'Mar':31, 'Apr':30}
repr(months)




# %% String formatting

# The `format` method considers using some brackets marks `{}` with positional numbers inside:
"A {0} triangle is composed of {1} equal {2}".format("isosceles", "two", "sides")

# To use variables inside:
w, h = 10, 5
S = w*h
"The surface of a rectangle of sides {0} and {1} is {2}".format(w, h, S)

# It is also possible to assign some **names** to the marks:
"The surface of a rectangle of sides {width} and {height} is {surface}".format(width=w, height=h, surface=S)

# The number *n* of characters allocated for printing can be **controlled** by:
"The surface is {0:>7}".format(S)


# The modulo operator (`%`) is:
"A %s triangle is composed of %s equal %s" % ("isosceles", "two", "sides")

# Similarly, if we need to print float number:
"Surface is %f" % (5.65)

# We can control the number of total digits and decimal digits by setting the width (`w`) and precision (`p`) fields:
"Surface is %6.2f" % (5.6534)
"Surface is %-6.2f" % (5.6534)

# The modulo operator can be also used for printing variables inside a dictionary:
numbers = {'e': 2.718, 'pi': 3.14159}
print("%(pi).2f -- %(pi).4f -- %(e).2f" % numbers)


# The third and last approach is based on the string interpolation, or simply f-strings:
value = 42
message = f"The answer is simply {value}"
print(message)

# Also in this case we can use the width and precision fields:
pi = 3.14159
print(f"pi is {pi:{7}.{2}f}")
