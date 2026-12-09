# -*- coding: utf-8 -*-
"""
This example illustrates how a YAML experiment configuration can be loaded
safely from Python. The resulting configuration object provides a reproducible
source for parameters such as random seeds and model settings throughout the
experiment.

Created on Wed Sep 23 11:40:00 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""


from pathlib import Path
import yaml


with Path("../data/config.yml").open("r", encoding="utf-8") as file:
    config = yaml.safe_load(file)


seed = config["seed"]
n_estimators = config["model"]["n_estimators"]
