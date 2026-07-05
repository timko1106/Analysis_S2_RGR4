#!/bin/python3

from typing import Callable
from common import Vec, dtype, func
import numpy as np

# [f, a, b, k]
# k - число точек
type quad = Callable[[func, dtype, dtype, int], dtype]

def trapezoid (f : func, a : dtype, b : dtype, k : int) -> dtype:
	F = f (np.linspace (a, b, k + 1))
	h = (b - a) / k
	return h * (F.sum () - (F[0] + F[-1]) / 2)

def simpson (f : func, a : dtype, b : dtype, k : int) -> dtype:
	# Total points: 2 * k + 1
	# Outer: k + 1 with delta = (b - a) / k
	# Inner: k starting from a + (b - a) / (2 * k) to b - (b - a) / (2 * k)
	# 1 / 3 * h * [1;4;1]
	# Outer: 1
	# Inner: 4
	# Bounds: 2
	h = (b - a) / (2 * k)
	F = f (np.linspace (a, b, 2 * k + 1))
	inner = F[1:-1:2]
	outer = F[2:-1:2]
	return h * (4 * (inner.sum ()) + 2 * (outer.sum ()) + (F[-1] + F[0])) / 3

