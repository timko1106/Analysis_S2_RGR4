#!/bin/python3

from __future__ import annotations
import numpy as np
import numpy.typing as npt
from typing import Callable, SupportsFloat, Tuple
from collections.abc import Iterable

type func = Callable[[SupportsFloat], SupportsFloat]
dtype = np.longdouble
type number = np.longdouble | np.double | dtype | float
type sequence = Iterable[number]
type indexed = tuple[number] | list[number] | np.typing.NDArray[Tuple[number], number]

Vec = npt.NDArray[dtype]


def log_rel_err (val : number, ideal : number) -> number:
	return -np.log10 (np.abs (val / ideal - 1))

def make_stable (array : sequence, count : int):
	return np.linspace (min (array), max (array), count)

def signed (x : number):
	x = float (x)
	return (f"({x})" if x < 0 else str (x))
