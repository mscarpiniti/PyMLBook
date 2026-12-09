# -*- coding: utf-8 -*-
"""
This example uses Python's logging module to record the execution of a
machine-learning experiment.
Important events, configuration values, and final performance measures are
written to a persistent log file, providing a chronological record of how the
experiment was executed.

Created on Wed Sep 23 11:43:06 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""


import random
import numpy as np
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from pathlib import Path
import yaml


with Path("../data/config.yml").open("r", encoding="utf-8") as file:
    config = yaml.safe_load(file)


seed = config["seed"]
n_estimators = config["model"]["n_estimators"]



random.seed(seed)
rng = np.random.default_rng(seed)


X, y = load_wine(return_X_y=True)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    stratify=y,
    random_state=seed
)

model = RandomForestClassifier(
    n_estimators=200,
    random_state=seed,
    n_jobs=1
)



# %% Logging

import logging

logging.basicConfig(
    filename="../data/experiment.log",
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)

logging.info("Training started")
logging.info("seed=%d, n_estimators=%d", seed, n_estimators)

model.fit(X_train, y_train)
score = model.score(X_test, y_test)

logging.info("test_accuracy=%.4f", score)
logging.info("Training completed")



# %%

import json


results = {
    "seed": seed,
    "test_accuracy": float(score),
    "model": config["model"],
}

Path("../data/results.json").write_text(
    json.dumps(results, indent=2),
    encoding="utf-8"
)
