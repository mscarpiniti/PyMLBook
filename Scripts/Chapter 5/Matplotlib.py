# -*- coding: utf-8 -*-
"""
This script show the basic usage of the Matplotlib library to handle plots and 
perform simple figure customization.

Created on Mon April  27 11:55:21 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

# The Matplotlib is import as:
import matplotlib.pyplot as plt


# %% Basic plotting
import numpy as np

gaussian = lambda x : np.exp(-(0.5-x)**2/1.5)

x = np.arange(-2, 3, 0.01)
y = gaussian(x)

plt.figure()
plt.plot(x,y)
plt.grid()
plt.xlabel('x values')
plt.ylabel('exp(-(0.5-x)**2/1.5')
plt.title('Gaussian Function')    # For saving the figure
# plt.savefig('Gaussian.png')
plt.show()   # Not necessary in Spyder



# %% Customizing plots

# For example:
x  = np.arange(0, 2*np.pi, 0.01)
y1 = np.sin(x)
y2 = np.sin(2*x)
y3 = np.sin(3*x)
y4 = np.sin(4*x)

plt.figure()
plt.plot(x,y1, color='black', lw=1,   ls='-',  label='sin(x)')
plt.plot(x,y2, color='red',   lw=1.5, ls='--', label='sin(2x)')
plt.plot(x,y3, color='blue',  lw=2,   ls=':',  label='sin(3x)')
plt.plot(x,y4, color='green', lw=0.8, marker='+', label='sin(4x)')
plt.grid()
plt.xlabel('x')
plt.ylabel('Values')
plt.title('Sin Function')
plt.legend(loc='upper right')


# The `plt.subplots()` returns the figure and axes handles.
# Axes handles can be used alternatively to customize a plot. For example:
x = np.linspace(0, 50, 500)
y = np.sin(x) * np.exp(-x/10)

fig, ax = plt.subplots(figsize=(8, 2))
ax.plot(x, y, lw=2)
ax.set_xlim(0, 45)
ax.set_ylim(-1, 1)
ax.set_xlabel('x', labelpad=5, fontsize=18, fontname='serif', color='blue')
ax.set_ylabel('f(x)', labelpad=15, fontsize=18, fontname='serif', color='blue')
ax.set_title('axis labels and title example', fontsize=16, fontname='serif', color='blue')



# %% Subplots

# Axes handles are particularly useful when creating multiple subplots. For example:
x  = np.arange(0, 2*np.pi, 0.01)
y1 = np.sin(x)
y2 = np.sin(2*x)
y3 = np.sin(3*x)
y4 = np.sin(4*x)

# Create a sub-plot in 2x2 layout
fig, ax = plt.subplots(2, 2, figsize=(6, 6))

ax[0, 0].set_title("Sin(x)")
ax[0, 0].plot(x, y1)
ax[0, 0].grid()

ax[0, 1].set_title("Sin(2x)")
ax[0, 1].plot(x, y2)
ax[0, 1].grid()

ax[1, 0].set_title("Sin(3x)")
ax[1, 0].plot(x, y3)
ax[1, 0].grid()

ax[1, 1].set_title("Sin(4x)")
ax[1, 1].plot(x, y4)
ax[1, 1].grid()

ax[1, 1].set_xlabel("x")
ax[1, 0].set_xlabel("x")
ax[0, 0].set_ylabel("y")
ax[1, 0].set_ylabel("y")


# Otherwise, we can proceed in a more traditional way (which always produce the previous figure):
plt.figure(figsize=(6, 6))

plt.subplot(2,2,1)    # First subplot
plt.plot(x, y1)
plt.grid()
plt.title("Sin(x)")
plt.ylabel("y")

plt.subplot(2,2,2)    # Second subplot
plt.plot(x, y2)
plt.grid()
plt.title("Sin(2x)")

plt.subplot(2,2,3)    # Third subplot
plt.plot(x, y3)
plt.grid()
plt.title("Sin(3x)")
plt.xlabel("x")
plt.ylabel("y")

plt.subplot(2,2,4)    # Fourth subplot
plt.plot(x, y4)
plt.grid()
plt.title("Sin(4x)")
plt.xlabel("x")