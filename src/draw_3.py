#!/bin/python3

import numpy as np
import pandas as pd

from scipy.signal import argrelmax, argrelmin

from common import Vec, dtype
from fourier import Fourier
from plotting import Figure

def dividers (n : int) -> list[int, ...]:
	divs = []
	for i in range (1, int (n ** .5) + 1):
		if n % i == 0:
			divs.append (i)
			x = n // i
			if x == i:
				break
			divs.append (x)
	divs.sort ()
	return divs

# Можно передать хоть тренировочные данные
def process_data (y : Vec, T : int, degree : int = 2) \
			-> tuple[tuple[Vec, Vec], \
				tuple[Vec, Vec, Vec, Vec, Vec]]:
	n = len (y)
	t = np.arange (n)
	divs = np.array (dividers (2 * T))[:-1]
	k = len (divs)

	# Выделить и убрать линию тренда
	if isinstance (y, pd.Series):
		y = y.to_numpy ()

	y_log = np.log (y)

	trend_coeffs = np.polyfit (t, y_log, degree)
	trend = np.polyval (trend_coeffs, t)
	y_notrend = y_log - trend

	# Общее БПФ для оценки периода
	fft = np.fft.rfft (y_notrend)
	q = fft.shape[0]
	d_expanded = np.tile (divs, (q, 1))

	fft_freqs = np.fft.rfftfreq (n, 1)
	assert fft_freqs.shape == fft.shape, (fft_freqs.shape, fft.shape)
	fft_freqs[0] = 1
	fft_periods = 1 / fft_freqs
	p_expanded = np.tile (fft_periods, (k, 1)).T
	Period = fft[fft_periods == T]
	print (Period, np.abs (Period), np.max (np.abs (fft)))
	filtered = fft.copy ()
	deltas = np.abs (d_expanded - p_expanded) > 0.5
	bools = np.all (deltas, axis = 1)
	filtered[bools] = 0

	scaled_filtered = np.fft.irfft (filtered, n = n)

	y_restored = np.exp (scaled_filtered + trend)

	return ((trend_coeffs, scaled_filtered), \
		(np.exp (trend), trend, y_notrend, scaled_filtered, y_restored))

def main ():
	fig = Figure ((2, 1), dpi = 150)
	fig.allow_tex ()
	fig.set_suptitle ("MilkProduction FFT Approximation") # AirPassengers

	df = pd.read_csv ("../monthly-milk-production-pounds.csv")
	# включено по умолчанию
	df['Month'] = pd.to_datetime (df['Month']) # , infer_datetime_format = True)
	df = df.set_index (['Month'])
	
	line = df['Monthly milk production (pounds per cow)'] # Passengers
	index = df.index
	line_numpy = line.to_numpy ()
	mins, maxes = argrelmin (line_numpy), argrelmax (line_numpy)
	print ("Minimums:", line.iloc[mins])
	print ("Maximums:", line.iloc[maxes])
	_, data = process_data (line, 12)
	trend, tr_log, detrended, filtered, restored = data

	ax1 = fig.get_subplot (1)
	ax1.set_title ("Data processing")
	ax2 = fig.get_subplot (2)
	ax2.set_title ("Logarithmic scale processing")
	ax1.add_plot (index, line, label = "Source data", marker = '')
	ax1.add_plot (index, trend, label = "Detected trend curve", marker = '')
	#ax2.add_plot (index, tr_log, label = "Detected trend curve", marker = '')
	ax2.add_plot (index, detrended, label = "Removed trend", marker = '')
	ax2.add_plot (index, filtered, label = "FFT Transformation", marker = '')
	ax1.add_plot (index, restored, label = "FFT Restored", marker = '')
	ax1.autoconfig ()
	ax2.autoconfig ()
	fig.add_padding (pad = 3.5)

	fig.savefig ("../img/plot3_2.png")
	fig.show ()

	
if __name__ == "__main__":
	main ()
