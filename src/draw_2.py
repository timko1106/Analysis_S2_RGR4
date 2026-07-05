#!/bin/python3

from common import dtype, Vec
from fourier import trapezoid, simpson, quad, Coefficients, FFTBased, \
			QuadBased, Fourier, Analytical
from plotting import Figure
import numpy as np
pi = np.pi
tau = 2 * pi

f1 = lambda x: x
f2 = np.abs
f3 = np.sign

def f1_analytic (n : int) -> tuple[Vec, Vec]:
	m = np.arange (1, n + 1)
	return (np.zeros (n + 1), 2 * (-1) ** (m + 1) / m)

def f2_analytic (n : int) -> tuple[Vec, Vec]:
	m = np.arange (1, n + 1)
	return (np.concat ([(pi,), -(4 / pi) * ((m % 2) / m) ** 2]), np.zeros (n))

def f3_analytic (n : int) -> tuple[Vec, Vec]:
	m = np.arange (1, n + 1)
	return (np.zeros (n + 1), (4 / pi) * ((m % 2) / m))

f, f_analytic = f3, f3_analytic
f_print = lambda x: f ((x + pi) % tau - pi)

def main () -> None:
	N = [6, 8, 20, 68]
	fig = Figure ((2, 2), dpi = 150)
	fig.allow_tex ()
	a, b = -np.pi - 0.5, np.pi + 2
	methods : list[Coefficients, ...] = [QuadBased (trapezoid, 10), \
			QuadBased (simpson, 10), FFTBased (), Analytical (None)]
	names : list[str, ...] = ["Trapezoid quadrature", \
				"Simpson quadrature", \
				"FFT",
				"Analytic"]
	X = np.linspace (a, b, 101)
	F1 = f (X)
	F = f_print (X)
	fig.set_suptitle ("$f(x)=\\mathrm{sgn}{(x)}$")

	for i in range (2):
		for j in range (2):
			idx = 2 * i + j
			ax = fig.get_subplot (idx + 1)
			n = N[idx]
			ax.set_title (f"n = {n}")
			# ax.add_plot (X, F1, label = "Source function", marker = '')
			# ax.add_plot (X, F, label = "Periodic function", marker = '')
			methods[-1]._f = f_analytic
			Q = max (n // 2, 10)
			methods[0]._k, methods[1]._k = Q, Q
			for method, name in zip (methods, names):
				fourier = Fourier (n, *method.generate_coeffs (f, n))
				ax.add_plot (X, fourier (X) - F, label = name, marker = "")
			ax._plot.axvline (-np.pi)
			ax._plot.axvline (np.pi)
			ax.autoconfig (fontsize = 8, add_legend = ((i, j) == (0, 1)))
	fig.add_padding ()
	fig.savefig ("../img/plot2_3.png")
	fig.show ()

if __name__ == "__main__":
	main ()