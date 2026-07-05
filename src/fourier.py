#!/bin/python3

from abc import ABC, abstractmethod
from typing import override

import numpy as np

from common import dtype, Vec, func
from quads import simpson as simpson, trapezoid as trapezoid, quad

tau = 2 * np.pi

class Coefficients (ABC):
	def __init__ (self):
		pass
	
	# b - a = 2pi
	@abstractmethod
	def _generate (self, f : func, n : int, a : dtype, b : dtype) -> tuple[Vec, Vec]:
		raise NotImplementedError (f"Function generate_coeffs should be overriden in {self.__class__}")
	
	# (n + 1, n)
	def generate_coeffs (self, f : func, n : int, a : dtype = -np.pi, b : dtype = np.pi) -> tuple[Vec, Vec]:
		delta = b - a
		k = delta / tau
		start = a / k
		return self._generate ((lambda x: f (x * k)), n, start, start + tau)


class QuadBased (Coefficients):
	def __init__ (self, f : quad, k : int):
		super ().__init__ ()
		self._f = f
		self._k = k
	
	@override
	def _generate (self, f : func, n : int, a : dtype, b : dtype) -> tuple[Vec, Vec]:
		A = np.array ([self._f ((lambda x: f (x) * np.cos (k * x)), a, b, max (self._k, 4 * k)) / np.pi for k in range (n + 1)])
		B = np.array ([self._f ((lambda x: f (x) * np.sin (k * x)), a, b, max (self._k, 4 * k)) / np.pi for k in range (1, n + 1)])
		return (A, B)

class Analytical (Coefficients):
	def __init__ (self, f : Callable[[int], tuple[Vec, Vec]]):
		super ().__init__ ()
		self._f = f
	
	@override
	def _generate (self, f : func, n : int, a : dtype, b : dtype) -> tuple[Vec, Vec]:
		return self._f (n)

class FFTBased (Coefficients):
	@staticmethod
	def _min_N (n : int) -> int:
		return 1 << max (n.bit_length () + 2, 3)

	def __init__ (self):
		super ().__init__ ()
	
	@override
	def _generate (self, f : func, n : int, a : dtype, b : dtype) -> tuple[Vec, Vec]:
		N = FFTBased._min_N (n)
		dx = tau / N
		x = a + np.arange (N) * dx
		y = f (x)
		X = np.fft.fft (y)
		X_sliced = X[:n + 1]

		m = np.arange (n + 1)
		Xadj = (2 / N) * X_sliced * np.exp (-1j * m * a)
		a_coeffs = np.real (Xadj)
		b_coeffs = -np.imag (Xadj[1:])
		return a_coeffs, b_coeffs

class Fourier:
	def __init__ (self, n : int, a_coeffs : Vec, b_coeffs : Vec, a : dtype = -np.pi, b : dtype = np.pi):
		self._start = a_coeffs[0] / 2.0
		self._a_coeffs = a_coeffs[1:]
		self._b_coeffs = b_coeffs
		k = (b - a) / tau
		# print (f"{n}: {k}, {a_coeffs}, {b_coeffs}")
		self._m = np.arange (1, n + 1) / k
	
	def __call__ (self, x : Vec) -> Vec:
		# x = x / self._k
		mx_matrix = np.outer (self._m, x)
		# k-я строка: k * i / norm
		f_restored = (self._start + \
			self._a_coeffs @ np.cos (mx_matrix) + \
			self._b_coeffs @ np.sin (mx_matrix))
		return f_restored
