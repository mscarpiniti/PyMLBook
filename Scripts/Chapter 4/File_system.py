# -*- coding: utf-8 -*-
"""
This script shows the basic syntax for handling the file system and how to write
simple programs.

Created on Thu April  23 15:03:34 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# %% File system

# An absolute path can be defined explicitly or constructed by combining a base path with a relative one:
path1 = "C:/example/cwd/mydir/"
base_path = "C:/example/"
path2 = base_path + "mydir/data/"

# Relative paths use a dot (`.`) or two dots (`..`) before the folder name:
data_path = "./data/"
save_path = "../results/mytest/"

# The current directory and its content are retrieved as:
import os

os.getcwd()
os.listdir(os.curdir)



# The `path.join` and `path.split` functions concatenate names into a path or
# split the current file or directory from the rest of the path:
os.path.join('data', 'audio', 'raw')
os.path.split('data\\audio\\raw')

# Similarly, `path.basename` and `path.dirname` return the file name and the path,
# while `path.splitext` **splits** the file extension from the rest of the path:
os.path.basename('data\\audio\\raw\\test.wav')
os.path.dirname('data\\audio\\raw\\test.wav')
os.path.splitext('data\\audio\\raw\\test.wav')

# The constant `name` will return `'nt'` for Windows and `'posix'` for Unix/Linux and MacOS:
os.name


# We can check if a path or file exist:
os.path.exists("C:/Michele/Python/mydir/")
os.path.isdir("C:/Michele/Python/mydir/")
os.path.isfile("C:/Michele/Python/mydir/ijsfgd.tst")



# %% Python programs

# Code is organized in modules. Private functions use an underscore symbol(`_`) as prefix:
"""modtest file"""
def fun1(x):    # Public function
    return x

def _fun2(x):   # Hidden function
    return x


# The `sys.argv` capture this optional arguments:
import sys

def main():
    print(sys.argv)


# %% For more structured command-line interfaces it is possible to use the `argparse` module:
from argparse import ArgumentParser

def main():
    parser = ArgumentParser()
    parser.add_argument("indent", type=int, help="indent for report")
    parser.add_argument("input_file", help="read data from this file")
    parser.add_argument("-f", "--file", dest="filename",
                  help="write report to FILE", metavar="FILE")
    parser.add_argument("-x", "--xray",
                  help="specify xray strength factor")
    parser.add_argument("-q", "--quiet", action="store_false",
                  dest="verbose", default=True,
                  help="don't print status messages to stdout")

    args = parser.parse_args()


if __name__ == '__main__':
    main()
# else:
#     module-specific code if any