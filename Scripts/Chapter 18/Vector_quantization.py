# -*- coding: utf-8 -*-
"""
This example illustrates vector quantization as an application of clustering to
image compression.
The RGB pixels of an image are grouped into a limited number of representative
colors using Mini-Batch K-means, and each original pixel is replaced by the
centroid of its assigned cluster to obtain a compressed color representation.

Created on Sun Sep 20 18:13:56 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""


import matplotlib.pyplot as plt
import numpy as np
from sklearn.cluster import MiniBatchKMeans
from sklearn.datasets import load_sample_image


n_colors = 64

image = load_sample_image("china.jpg")
image = np.asarray(image, dtype=np.float64) / 255.0

height, width, channels = image.shape
pixels = image.reshape(-1, channels)

rng = np.random.default_rng(0)
subset_size = min(10_000, pixels.shape[0])
indices = rng.choice(pixels.shape[0], size=subset_size, replace=False)


quantizer = MiniBatchKMeans(
    n_clusters=n_colors,
    n_init=3,
    batch_size=1024,
    random_state=0,
)
quantizer.fit(pixels[indices])

labels = quantizer.predict(pixels)
codebook = quantizer.cluster_centers_
quantized = codebook[labels].reshape(image.shape)


plt.figure()
plt.imshow(image)
plt.axis("off")
plt.title("Original image")

plt.figure()
plt.imshow(np.clip(quantized, 0.0, 1.0))
plt.axis("off")
plt.title(f"Quantized image ({n_colors} colors)")
plt.show()
