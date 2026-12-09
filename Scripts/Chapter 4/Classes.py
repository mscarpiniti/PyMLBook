# -*- coding: utf-8 -*-
"""
This script shows the basic Python syntax for handling the object-oriented 
programming style and inheritance.

Created on Thu April  23 17:24:41 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# Python is fully object-oriented, and classes are defined as:
# In a class's method, the first argument is usually called `self` by convention:
class Complex(object):
    """Represents a complex number."""

    def __init__(self, re, im):
        self.re = re
        self.im = im

    def __str__(self):
        return "%d%+dj" % (self.re, self.im)

    def real(self):
        return self.re

    def imag(self):
        return self.im

    def abs(self):
        """Return the magnitude."""
        return (self.re**2 + self.im**2) ** 0.5


    # Operation overloading
    def __add__(self, other):
        """Returns the sum of the numbers."""
        new_re = self.re + other.re
        new_im = self.im + other.im
        return Complex(new_re, new_im)

    def __mul__(self, other):
        """Returns the product of the numbers."""
        new_re = self.re * other.re - self.im * other.im
        new_im = self.re * other.im + self.im * other.re
        return Complex(new_re, new_im)


    def __lt__(self, other):
        """Returns |self| < |other|."""
        m1 = self.abs()
        m2 = other.abs()
        return m1 < m2

    def __gt__(self, other):
        """Returns |self| > |other|."""
        m1 = self.abs()
        m2 = other.abs()
        return m1 > m2

    def __eq__(self, other):
        """Returns self == other."""
        return ((self.re == other.re) and (self.im == other.im))


# Using the previous class:
z1 = Complex(3, 5)
z2 = Complex(2, -1)
print(z1.real())

z = z1 + z2
print(z)

print(z1 < z2)



# %% Advanced topics

# In order to get the value of a variable or to change its current value, we can
# resort to the getter and setter methods:
class People():
    def __init__(self, name, surname, age=0):
        self.name = name
        self.surname = surname
        self.__age = age

    # Getter method
    def get_age(self):
        return self.__age

    # Setter method
    def set_age(self, a):
        self.__age = a


# Static methods are defined by using the decorator `@staticmethod`:
class MyClass():
    def __init__(self, value):
        self.value = value

    @staticmethod
    def get_max_value(x, y):
        return max(x, y)


obj = MyClass(10)  # Create an instance of MyClass
print(MyClass.get_max_value(20, 30))
print(obj.get_max_value(20, 30))



# Class methods are defined by using the decorator `@classmethod`:
from datetime import date

class Person():
    def __init__(self, name, age):
        self.name = name
        self.age = age

    @classmethod   # used to create the object by birth year
    def fromBirthYear(cls, name, year):
        return cls(name, date.today().year - year)

person = Person.fromBirthYear('Michele', 2000)
print(person.age)


# %% Inheritance

# Inheritance allows a class (child or derived class) to reuse and extend the
# functionality of another class (parent or base class):
class Person():   # Parent or base class
    def __init__(self, fname, lname):
        self.firstname = fname
        self.lastname  = lname

    def printname(self):
        print(self.firstname, self.lastname)

class Student(Person):   # Child or derived class
    def __init__(self, fname, lname, year):
        super().__init__(fname, lname)
        self.graduationyear = year

    def welcome(self):
        print("Welcome", self.firstname, self.lastname, "to the class of", self.graduationyear)


person1 = Person('Michele', 'Scarpiniti')
person2 = Student('Mario', 'Rossi', 2020)

person1.printname()
person2.printname()
person2.welcome()
