# -*- coding: utf-8 -*-
"""
This example uses t-distributed Stochastic Neighbor Embedding to visualize the
high-dimensional handwritten-digits dataset in two dimensions.
The method emphasizes preservation of local neighborhood relationships and is
primarily intended for exploratory visualization rather than as a transformation
for future unseen observations.

Created on Wed Jul 29 17:35:04 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.datasets import load_digits
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt


X, y = load_digits(return_X_y=True)


tsne = TSNE(n_components=2)
X_embedded = tsne.fit_transform(X)

print("Dimension of input space:", X.shape[1])
print("Dimension of embedded space:", X_embedded.shape[1])


plt.figure()
sc = plt.scatter(X_embedded[:, 0], X_embedded[:, 1], c=y,
            edgecolor='none', alpha=0.5, cmap='tab10')
plt.xlabel('t1')
plt.ylabel('t2')
plt.title('2-dimensional TSNE projections')
cb = plt.colorbar(sc, label='Class number', ticks=range(10))
# cb.set_ticklabels(np.arange(1,11))
plt.clim(-0.5, 9.5)
