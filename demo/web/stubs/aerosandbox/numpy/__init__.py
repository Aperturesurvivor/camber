"""The NumPy helpers that NeuralFoil uses, with the same formulas as AeroSandbox 4.2.9 (Peter Sharpe, MIT License)."""

import numpy as _np
from numpy import *  # noqa: F403


def sind(x):
    return _np.sin(_np.radians(x))


def cosd(x):
    return _np.cos(_np.radians(x))


def clip(x, min, max):
    return _np.fmin(_np.fmax(x, min), max)


def swish(x, beta=1.0):
    return x / (1 + _np.exp(-beta * x))


def length(array) -> int:
    try:
        return len(array)
    except TypeError:
        return 1
