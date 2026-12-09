# -*- coding: utf-8 -*-
"""
This example applies DBSCAN, HDBSCAN, and OPTICS to both blobs and two-moons
datasets containing nonconvex groups.
The algorithms identify clusters as connected regions of sufficiently high density
and can explicitly label isolated observations as noise, illustrating an important
alternative to centroid-based clustering.

Created on Sun Sep 20 17:49:23 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from sklearn.cluster import DBSCAN
from sklearn.datasets import make_blobs
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt



# %% BLOBS Version

X_blobs, y_blobs = make_blobs(
    n_samples=1000,
    n_features=2,
    centers=3,
    cluster_std=0.5,
    random_state=0,
)


# %% BSCAN

model = make_pipeline(StandardScaler(), DBSCAN(eps=0.25, min_samples=5))
labels_db = model.fit_predict(X_blobs)


# DBSCAN uses label -1 for noise observations.
print("Labels:", sorted(set(labels_db)))

X_scaled = StandardScaler().fit_transform(X_blobs)


plt.figure()
plt.scatter(X_scaled[labels_db == 0, 0], X_scaled[labels_db == 0, 1], s=50, marker='o', edgecolor='black', label='Cluster 1')
plt.scatter(X_scaled[labels_db == 1, 0], X_scaled[labels_db == 1, 1], s=50, marker='o', edgecolor='black', label='Cluster 2')
plt.scatter(X_scaled[labels_db == 2, 0], X_scaled[labels_db == 2, 1], s=50, marker='o', edgecolor='black', label='Cluster 3')
plt.legend(scatterpoints=1)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("DBSCANs clustering")
plt.show()



# %% HDBSCAN

from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import StandardScaler

X_scaled = StandardScaler().fit_transform(X_blobs)

hdb = HDBSCAN(min_cluster_size=20, min_samples=5)
labels_hdb = hdb.fit_predict(X_scaled)


plt.figure()
plt.scatter(X_scaled[labels_hdb == 0, 0], X_scaled[labels_hdb == 0, 1], s=50, marker='o', edgecolor='black', label='Cluster 1')
plt.scatter(X_scaled[labels_hdb == 1, 0], X_scaled[labels_hdb == 1, 1], s=50, marker='o', edgecolor='black', label='Cluster 2')
plt.scatter(X_scaled[labels_hdb == 2, 0], X_scaled[labels_hdb == 2, 1], s=50, marker='o', edgecolor='black', label='Cluster 3')
plt.legend(scatterpoints=1)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("HDBSCAN clustering")
plt.show()



# %% OPTICS

from sklearn.cluster import OPTICS

opt = OPTICS(min_samples=15)
labels_opt = opt.fit_predict(X_scaled)


plt.figure()
plt.scatter(X_scaled[labels_opt == 0, 0], X_scaled[labels_opt == 0, 1], s=50, marker='o', edgecolor='black', label='Cluster 1')
plt.scatter(X_scaled[labels_opt == 1, 0], X_scaled[labels_opt == 1, 1], s=50, marker='o', edgecolor='black', label='Cluster 2')
plt.scatter(X_scaled[labels_opt == 2, 0], X_scaled[labels_opt == 2, 1], s=50, marker='o', edgecolor='black', label='Cluster 3')
plt.legend(scatterpoints=1)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("OPTICS clustering")
plt.show()



# %% MOONS Version

from sklearn.datasets import make_moons


X_moons, y_moons = make_moons(
    n_samples=500,
    noise=0.06,
    random_state=0,
)


# %% DBSCAN

model = make_pipeline(StandardScaler(), DBSCAN(eps=0.25, min_samples=5))
labels_db = model.fit_predict(X_moons)


# DBSCAN uses label -1 for noise observations.
print("Labels:", sorted(set(labels_db)))

X_scaled = StandardScaler().fit_transform(X_moons)


plt.figure()
plt.scatter(X_scaled[labels_db == 0, 0], X_scaled[labels_db == 0, 1], s=50, marker='o', edgecolor='black', label='Cluster 1')
plt.scatter(X_scaled[labels_db == 1, 0], X_scaled[labels_db == 1, 1], s=50, marker='o', edgecolor='black', label='Cluster 2')
plt.legend(scatterpoints=1)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("DBSCAN clustering")
plt.show()



# %% HDBSCAN

from sklearn.cluster import HDBSCAN
from sklearn.preprocessing import StandardScaler

X_scaled = StandardScaler().fit_transform(X_moons)

hdb = HDBSCAN(min_cluster_size=20, min_samples=5)
labels_hdb = hdb.fit_predict(X_scaled)


plt.figure()
plt.scatter(X_scaled[labels_hdb == 0, 0], X_scaled[labels_hdb == 0, 1], s=50, marker='o', edgecolor='black', label='Cluster 1')
plt.scatter(X_scaled[labels_hdb == 1, 0], X_scaled[labels_hdb == 1, 1], s=50, marker='o', edgecolor='black', label='Cluster 2')
plt.legend(scatterpoints=1)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("HDBSCAN clustering")
plt.show()



# %% OPTICS

from sklearn.cluster import OPTICS

opt = OPTICS(min_samples=15)
labels_opt = opt.fit_predict(X_scaled)


plt.figure()
plt.scatter(X_scaled[labels_opt == 0, 0], X_scaled[labels_opt == 0, 1], s=50, marker='o', edgecolor='black', label='Cluster 1')
plt.scatter(X_scaled[labels_opt == 1, 0], X_scaled[labels_opt == 1, 1], s=50, marker='o', edgecolor='black', label='Cluster 2')
plt.legend(scatterpoints=1)
plt.xlabel("Feature 1")
plt.ylabel("Feature 2")
plt.title("OPTICS clustering")
plt.show()
