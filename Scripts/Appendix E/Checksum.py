# -*- coding: utf-8 -*-
"""
This example computes a SHA-256 checksum for a data file.
The checksum acts as a compact digital fingerprint of the file contents,
allowing an experiment to verify that exactly the same dataset artifact is
being used in a later run.

Created on Wed Sep 23 11:38:30 2026

@author: Michele Scarpiniti -- DIET Dpt. (Sapienza University of Rome)
"""

from pathlib import Path
import hashlib


def sha256_file(filename, chunk_size=1024 * 1024):
    digest = hashlib.sha256()

    with Path(filename).open("rb") as file:
        while chunk := file.read(chunk_size):
            digest.update(chunk)

    return digest.hexdigest()


print(sha256_file("../data/train.csv"))
