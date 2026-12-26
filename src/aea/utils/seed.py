"""Seed Python and NumPy without requiring a GPU dependency."""

import random

import numpy as np


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
