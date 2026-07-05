#!/bin/python3

import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib as mpl
import numpy as np
from datetime import datetime
from typing import Callable, SupportsFloat
import math
import random
import time
from common import number, indexed

class Plot:
	def __init__ (self, subplot : plt.Axes):
		self._plot = subplot
		self._any_labels = False
	
	def set_xticks (self, ticks):
		self._plot.set_xticks (ticks)
	def set_yticks (self, ticks):
		self._plot.set_yticks (ticks)
	
	def set_xlabel (self, label : str):
		self._plot.set_xlabel (label)
	
	def set_ticks (self, xticks, yticks):
		self.set_xticks (xticks)
		self.set_yticks (yticks)
	
	def get_ylim (self) -> tuple[number, number]:
		return self._plot.get_ylim ()
	
	def set_yformatter (self, func : Callable):
		self._plot.yaxis.set_major_formatter (mpl.ticker.FuncFormatter (func))
	
	def add_plot (self, X : indexed, Y : indexed, label : str = None, color : str = None, marker : str = 'o', linestyle : str = '-', markerfacecolor : str = None, markeredgecolor : str = None, linewidth : number = None):
		self._plot.plot (X, Y, label = label, color = color, marker = marker, linestyle = linestyle, markerfacecolor = markerfacecolor, markeredgecolor = markeredgecolor, linewidth = linewidth)
		if not (label is None):
			self._any_labels = True
	
	
	def fill_between (self, X : indexed, Y_1 : indexed, Y_2 : indexed, label : str, color : str = None, alpha : number = None, zorder : int = None, hatch : None | str = None):
		self._plot.fill_between (X, Y_1, Y_2, zorder = zorder, alpha = alpha, color = color, label = label, hatch = hatch)
		if not (label is None):
			self._any_labels = True
	
	def add_scatter (self, X : indexed, Y : indexed, s : number = None):
		self._plot.scatter (X, Y, s = s)

	
	def autoconfig (self, fontsize = 18, linestyle : str = '--', color : str = 'gray', alpha : number = 0.5, loc = 'upper right', add_legend : bool = True):
		if self._plot.get_legend () is None and self._any_labels and add_legend:
			self._plot.legend (fontsize = fontsize, loc = loc)
		self._plot.grid (linestyle = linestyle, color = color, alpha = alpha)
	
	def set_title (self, title : str):
		self._plot.set_title (title)

class Figure:
	def __init__ (self, sizes, figsize = (12, 12), dpi = 80):
		self._fig = plt.figure (figsize = figsize, dpi = dpi)
		self._sizes = sizes
	
	def _gen_cmap (N : int):
		cmap = plt.get_cmap ("hsv", N * 1.5)
		return tuple (mcolors.rgb2hex (cmap (i)) for i in range (N))
	def set_suptitle (self, title : str):
		self._fig.suptitle (title, fontsize = 18)
	
	def allow_tex (self):
		plt.rcParams['text.usetex'] = True
		plt.rcParams['text.latex.preamble'] = (
				r'\usepackage[T2A]{fontenc}' \
				r'\usepackage[utf8]{inputenc}' \
				r'\usepackage[russian]{babel}')

	
	def get_subplot (self, index : int, nrows : int = None, ncols : int = None) -> Plot:
		if nrows == None:
			nrows = self._sizes[0]
		if ncols == None:
			ncols = self._sizes[1]
		return Plot (self._fig.add_subplot (nrows, ncols, index))
	
	def add_padding (self, pad = 2.0):
		self._fig.tight_layout(pad = pad)

	def show (self):
		plt.show (block = True)
	
	def savefig (self, filename : str):
		plt.savefig (filename)
