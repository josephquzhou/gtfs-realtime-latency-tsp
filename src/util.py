from argparse import ArgumentParser
from pathlib import Path

import bz2
import os
import pandas as pd
import helper

data_keys = ['vin','trip_id','curr_stop_seq','tod','trip_dist','occu']
df_keys = {'vin_trip':[],'curr_stop_seq':[],'tod':[],'trip_dist':[],'occu':[]}

loc_features = ['tod','speed','trip_dist','segment','time_increase','travel_time']
dwell_features = ['speed','tod','travel_time','trip_dist','segment','occu','stop','headway']


def readFiles(directory):
	data_df = pd.DataFrame(df_keys)
	for filename in sorted(os.listdir(directory)):
		if 'mldata.log' in filename:
			print ('Reading file: {}'.format(filename))
			if filename.endswith('.bz2'):
				with bz2.BZ2File(os.path.join(directory, filename), 'r') as fh:
					readData(filename,fh,True,data_df)
			else:
				with open(os.path.join(directory, filename), 'r') as fh:
					readData(filename,fh,False,data_df)
	if data_df.empty:
		raise ValueError(f'No observations for shape {helper.shape_id} in {directory}')
	return data_df

def readData(filename,fh,encoding,data_df):
	for l in fh:
		if encoding:
			l = str(l,encoding='utf-8')
		valid_entry = True;
		for d_key in data_keys:
			if not d_key in l:
				valid_entry = False
				break
		if valid_entry:
			try:
				shape_id = str(l.split('shape_id:')[1].strip().split(',')[0])
				if shape_id != helper.shape_id: continue

				date = str(l.split(' ')[0].strip())
				vin = str(l.split('vin:')[1].strip().split(',')[0])
				trip_id = str(l.split('trip_id:')[1].strip().split(',')[0])
				vin_trip = date+'-'+vin+'-'+trip_id
				curr_stop_seq = int(l.split('curr_stop_seq:')[1].strip().split(',')[0])
				tod = float(l.split('tod:')[1].strip().split(',')[0])
				trip_dist = float(l.split('trip_dist:')[1].strip().split(',')[0])
				occu = l.split('occu:', 1)[1].strip().split(',')[0].split()[0]
				data_df.loc[len(data_df)] = [vin_trip,curr_stop_seq,tod,trip_dist,occu]
			except Exception as e:
				print("exception: {} line:{}".format(e, l))

def drop_column(df, col):
	df = df.drop(col,axis=1)
	return df

def at_stop(trip_dist):
	for stop_id in helper.selected_stops:
		stop_range = helper.selected_stops[stop_id]['stop_range']
		if stop_range[0] <= trip_dist <= stop_range[1]:
			return stop_id
	return -1

def at_intersection(trip_dist):
	for light_range in helper.light_ranges:
		if light_range[0] <= trip_dist <= light_range[1]:
			return True
	return False

def get_segment(trip_dist):
	for i in range(len(helper.segments)):
		if helper.segments[i][0] <= trip_dist <= helper.segments[i][1]:
			return i
	return -1

def get_df_train_test(df, test_size=0.2):
	n_rows = len(df)
	# n_rows = df['arrival_ts'].count()
	n_split = int(n_rows * (1-test_size))
	df_train = df.iloc[:n_split,:]
	df_test = df.iloc[n_split:,:]
	return df_train, df_test

def get_X_y(df_train, df_test, x_features, y_feature):
	X_train = df_train[x_features]
	y_train = df_train[y_feature]
	X_test = df_test[x_features]
	return X_train, y_train, X_test

def cleanData(data_df):
	# 1. midnight data may have 23.999 or 0.003 issue
	# data_df = data_df[(0.5 < data_df['tod']) & (data_df['tod'] < 23.5)] # 23.5
	data_df = data_df[data_df['tod']>0.5]
	data_df = data_df[data_df['tod']<23.5] # 23.5
	# 2. apply test trip segement
	trip_st = helper.test_dists[0]
	trip_et = helper.test_dists[1]
	data_df = data_df[data_df['trip_dist'].between(trip_st,trip_et)]
	return data_df

def cleanIntersectionData(data_df):
	# exclude intersections rows
	# (to simplify: not prev index)
	for index, row in data_df.iterrows():
		if at_intersection(row['trip_dist']):
			data_df = data_df.drop(index)
	return data_df

def cleanStopData(data_df):
	for index, row in data_df.iterrows():
		if at_stop(row['trip_dist']) >= 0:
			data_df = data_df.drop(index)
	return data_df

def cleanLowQualityData(data_df):
	# 2. remove time_increase > mbta_mean+-3*sigma = [2,13], speed limit: 13 (30miles/hour)
	data_df = data_df[data_df['time_increase']<13]
	data_df = data_df[(data_df['dist_increase']/data_df['time_increase'])<13]
	return data_df

def replaceOccu(data_df):
	for ind in data_df.index:
		if data_df['occu'][ind] == 'EMPTY':
			data_df.at[ind,'occu'] = 0.0
		elif data_df['occu'][ind] == 'MANY_SEATS_AVAILABLE':
			data_df.at[ind,'occu'] = .25
		elif data_df['occu'][ind] == 'FEW_SEATS_AVAILABLE':
			data_df.at[ind,'occu'] = 0.5
		elif data_df['occu'][ind] == 'FULL':
			data_df.at[ind,'occu'] = 1.25
		elif data_df['occu'][ind] == 'None':
			data_df.at[ind,'occu'] = .3
		else:
			data_df.at[ind,'occu'] = 0.001
	return data_df

def print_results(model, perf, df_test_results, x_features):
	print ('  ==> {} prediction performance: {:.2%}'
		' mean: {:.2f} std: {:.2f} ranges: [{:.1f},{:.1f}]'
		' features: {}'.format(model,
		perf, df_test_results['diff'].mean(),
		df_test_results['diff'].std(),df_test_results['diff'].min(),
		df_test_results['diff'].max(),x_features))


def experiment_args(description, training=False):
    parser = ArgumentParser(description=description)
    parser.add_argument("log_dir", type=Path, help="directory containing mldata.log files")
    parser.add_argument("--route", choices=helper.ROUTES, default="66")
    parser.add_argument("--output-dir", type=Path)
    if training:
        parser.add_argument("--smoke-test", action="store_true", help="fit one candidate per model")
    args = parser.parse_args()
    helper.select_route(args.route)
    if args.output_dir is None:
        args.output_dir = Path(__file__).resolve().parents[1] / "data" / f"route_{args.route}"
    return args


def training_split(df):
    train, test = get_df_train_test(df, 0.2)
    if len(train) < 5 or test.empty:
        raise ValueError("After filtering, at least five training rows and one test row are required.")
    return train, test


def training_grid(grid, smoke_test):
    if not smoke_test:
        return grid
    reduced = {key: values[:1] for key, values in grid.items()}
    if "regressor__solver" in reduced:
        reduced["regressor__solver"] = ["adam"]
        # The synthetic demo uses a looser loss tolerance to keep fits short.
        reduced["regressor__tol"] = [0.01]
    return reduced
