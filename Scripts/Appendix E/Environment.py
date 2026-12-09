# -*- coding: utf-8 -*-
"""
This example illustrates how the computational environment of an experiment can
be documented.
The Python version, operating system, NumPy version, and Scikit-learn version
are collected so that software differences affecting numerical results can later
be identified.

Created on Wed Sep 23 11:34:44 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

import platform
import sys
import numpy as np
import sklearn

environment = {
    "python": sys.version,
    "platform": platform.platform(),
    "numpy": np.__version__,
    "scikit_learn": sklearn.__version__,
}

print(environment)
