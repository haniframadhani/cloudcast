"""Reproducibility helper."""

from __future__ import annotations

import random

import numpy as np

from cloudcast.utils.seeding import set_seed


def test_same_seed_repeats_python_and_numpy_streams() -> None:
    set_seed(123)
    first = (random.random(), float(np.random.rand()))
    set_seed(123)
    second = (random.random(), float(np.random.rand()))
    assert first == second


def test_different_seeds_differ() -> None:
    set_seed(1)
    first = random.random()
    set_seed(2)
    assert random.random() != first
