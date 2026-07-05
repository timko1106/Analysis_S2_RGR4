#!/bin/python3

from draw_3 import *

def training (y : pd.Series, percent : int, T : int) -> tuple[pd.Series, pd.Series]:
	if isinstance (y, pd.Series):
		y = y.to_numpy ()
	n = len (y)
	count = int (np.ceil (n * percent / (100 * T))) * T
	return (y[:count], y[count:])

def predict_data (y : Vec, T : int, news : int, degree : int = 2) \
				-> tuple[Vec, Vec, Vec, Vec, Vec]:
	n = len (y)
	if isinstance (y, pd.Series):
		y = y.to_numpy ()
	params, _ = process_data (y, T, degree)
	trend_coeffs, scaled_filtered = params
	t = np.arange (n + news)
	scaled = np.concat ([scaled_filtered, scaled_filtered[:news]])
	trend = np.polyval (trend_coeffs, t)
	y_restored = np.exp (scaled + trend)
	return (np.exp (trend), trend, scaled, y_restored)

def main ():
	T = 12
	PERCENT = 83.3
	fig = Figure ((2, 1), dpi = 150)
	fig.allow_tex ()
	fig.set_suptitle (f"MilkProduction FFT Prediction ({PERCENT} \\% training data)") # AirPassengers

	df = pd.read_csv ("../monthly-milk-production-pounds.csv")
	# включено по умолчанию
	df['Month'] = pd.to_datetime (df['Month']) # , infer_datetime_format = True)
	df = df.set_index (['Month'])
	line = df['Monthly milk production (pounds per cow)'] # Passengers

	train, test = training (line, PERCENT, T)
	trains, tests = train.shape[0], test.shape[0]
	
	trend, tr_log, filtered, restored = predict_data (train, T, len (test))

	detrended = np.log (line) - tr_log

	ax1 = fig.get_subplot (1)
	ax1.set_title ("Data processing")
	ax2 = fig.get_subplot (2)
	ax2.set_title ("Logarithmic scale processing")
	index = df.index
	ax1.add_plot (index[:trains], train, label = "Training data", marker = '', linestyle = ':')
	ax1.add_plot (index[trains:], test, label = "Testing data", marker = '', linestyle = '-.')
	ax1.add_plot (index, trend, label = "Detected trend curve", marker = '', linestyle = '--')
	ax2.add_plot (index, detrended, label = "Removed trend", marker = '')
	ax2.add_plot (index, filtered, label = "FFT Transformation", marker = '')
	ax1.add_plot (index, restored, label = "FFT Restored", marker = '')
	ax1.autoconfig ()
	ax2.autoconfig ()
	fig.add_padding (pad = 3.5)

	fig.savefig ("../img/plot4_2.png")
	fig.show ()

	
if __name__ == "__main__":
	main ()
