# -*- coding: utf-8 -*-
"""
This example evaluates a clustering result using internal criteria that depend
only on the data and the estimated cluster assignments.
The silhouette coefficient, Calinski--Harabasz score, and Davies--Bouldin score
are used to quantify different aspects of cluster compactness and separation.

Created on Sun Sep 20 18:07:21 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""


import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs, make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)


X_moons, y_moons = make_moons(
    n_samples=500,
    noise=0.06,
    random_state=0,
)

X_scaled = StandardScaler().fit_transform(X_moons)

labels_eval = KMeans(
    n_clusters=2,
    n_init=10,
    random_state=0,
).fit_predict(X_scaled)


sample_silhouette = silhouette_samples(X_scaled, labels_eval)
mean_silhouette = silhouette_score(X_scaled, labels_eval)
ch_score = calinski_harabasz_score(X_scaled, labels_eval)
db_score = davies_bouldin_score(X_scaled, labels_eval)


print("Mean silhouette:", mean_silhouette)
print("Calinski-Harabasz:", ch_score)
print("Davies-Bouldin:", db_score)


# Plot silhouette
cluster_labels = np.unique(labels_eval)

from matplotlib import cm
y_ax_lower, y_ax_upper = 0, 0
yticks = []
for i, c in enumerate(cluster_labels):
    c_silhouette_vals = sample_silhouette[labels_eval == c]
    c_silhouette_vals.sort()
    y_ax_upper += len(c_silhouette_vals)
    color = cm.jet(float(i) / 3)
    plt.barh(range(y_ax_lower, y_ax_upper),c_silhouette_vals,height=1.0,edgecolor='none',color=color)
    yticks.append((y_ax_lower + y_ax_upper) / 2.)
    y_ax_lower += len(c_silhouette_vals)

silhouette_avg = np.mean(sample_silhouette)
plt.axvline(silhouette_avg, color="red", linestyle="--")
plt.yticks(yticks, cluster_labels + 1)
plt.ylabel('Cluster')
plt.xlabel('Silhouette coefficient')
plt.tight_layout()
plt.show()



# %%

"""
This example evaluates an estimated clustering when reference labels are available.
The Adjusted Rand Index and Adjusted Mutual Information are used to compare the
estimated and reference partitions while remaining invariant to arbitrary
permutations of the cluster identifiers.
"""

from sklearn.cluster import SpectralClustering
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

labels_eval = SpectralClustering(
    n_clusters=2,
    affinity="nearest_neighbors",
    n_neighbors=10,
    random_state=0,
).fit_predict(X_scaled)

ari = adjusted_rand_score(y_moons, labels_eval)
ami = adjusted_mutual_info_score(y_moons, labels_eval)

print("Adjusted Rand index:", ari)
print("Adjusted mutual information:", ami)
