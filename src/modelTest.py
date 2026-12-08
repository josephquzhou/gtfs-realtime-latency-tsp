from scipy.stats import t as student_t
import json
import pickle
import time
import pandas as pd
import helper
import util


y_feature = 'dist_increase'
accuracy_bounds = {'lb':-20,'ub':20}

loc_model = ''
dwell_model = ''

def addHeadway(df):
	for stop_id in helper.selected_stops.keys():
		stop_range = helper.selected_stops[stop_id]['stop_range']
		headway_tod = 0
		for vin_trip in df['vin_trip'].unique():
			df2 = df[(df['vin_trip']==vin_trip)].copy()
			df2=df2.sort_values(by=['trip_dist'])
			prev_stop_tod = -1
			stop_tod = -1
			for ind in df2.index:
				tod = df2['tod'][ind]
				trip_dist = df2['trip_dist'][ind]
				if trip_dist < stop_range[0]:
					prev_stop_tod = tod
				elif stop_range[0] <= trip_dist <= stop_range[1]:
					stop_tod = tod
					if headway_tod > 0:
						cond1 = (df['tod'] == tod)
						cond2 = (df['vin_trip'] == vin_trip)
						df.loc[cond1&cond2, 'headway'] = max(0,(tod-headway_tod)*3600)
				else:
					break
			if stop_tod == -1:
				if prev_stop_tod == -1:
					# for some vin_trip may miss the first bus stop
					print("JJJJ stop_id: {} prev stop after inds: [{} {}]".format(
						stop_id,prev_stop_tod,stop_tod))
					print("vin_trip: {} trip_dist: {}".format(
						vin_trip,trip_dist))
					continue
				if headway_tod > 0:
					cond1 = (df['tod'] == prev_stop_tod)
					cond2 = (df['vin_trip'] == vin_trip)
					df.loc[cond1&cond2, 'headway'] = max(0,(prev_stop_tod-headway_tod)*3600)
					df.loc[cond1&cond2, 'stop'] = stop_id
				headway_tod = prev_stop_tod
			else:
				headway_tod = stop_tod
	return df

def addColumns(df):
	df_new = pd.DataFrame(data=None,columns=df.columns)
	df_new.loc[:,'time_increase'] = [0.0]*len(df_new.index)
	df_new.loc[:,'dist_increase'] = [0.0]*len(df_new.index)
	df_new.loc[:,'speed'] = [0.0]*len(df_new.index)
	df_new.loc[:,'segment'] = [-1]*len(df_new.index)
	df_new.loc[:,'travel_time'] = [0.0]*len(df_new.index)
	df_new.loc[:,'stop'] = [-1]*len(df_new.index)
	df_new.loc[:,'headway'] = [-1]*len(df_new.index)

	for vin_trip in df['vin_trip'].unique():
		trip_start = len(df_new)
		df2 = df[(df['vin_trip']==vin_trip)].copy()
		df2=df2.sort_values(by=['tod'])
		df2=df2.reset_index(drop=True)
		# print(df2)
		prev_tod = ''
		prev_trip_dist = ''
		travel_start = 0.0
		for ind in df2.index:
			trip_dist = df2['trip_dist'][ind]
			segment = util.get_segment(trip_dist)
			# don't store the first and the last row
			# due to incomplete data (e.g. speed, time_increase, or dist_increase)
			if prev_tod == '':
				travel_start = df2['tod'][ind]
			else:
				tod_increase = (df2['tod'][ind] - prev_tod)*3600
				travel_time = (df2['tod'][ind] - travel_start)*3600
				stop = util.at_stop(trip_dist)
				if tod_increase <= 0:
					print('JJJJ Warning: tod_increase={}\ndf2:{}'.format(
						tod_increase, df2.loc[ind].to_string()))
					continue
				trip_increase = max(0, trip_dist - prev_trip_dist)
				speed = trip_increase/tod_increase
				prev_row = len(df_new) - 1
				if prev_row >= trip_start:
					df_new.at[prev_row, 'time_increase'] = tod_increase
					df_new.at[prev_row, 'dist_increase'] = trip_increase
				df_new.loc[len(df_new)] = list(df2.iloc[ind]) + [0,0,speed,segment,travel_time,stop,-1]
			prev_tod = df2['tod'][ind]
			prev_trip_dist = trip_dist
		# remove the last row
		if len(df_new) > trip_start:
			df_new = df_new.iloc[:-1].copy()
	return df_new

def get_correct_predictions(df, column_name):
	total = 0
	correct = 0
	diffs = []
	for idx in df.index:
		# note1: exclude bus stops
		at_stop = False
		trip_dist = df['trip_dist'][idx]
		for stop_range in helper.stop_ranges:
			if stop_range[0] <= trip_dist <= stop_range[1]:
				at_stop = True
				break
		if at_stop:
			diffs.append(-600)
			continue

		# note2: exclude signal intersections
		at_light = False
		trip_dist = df['trip_dist'][idx]
		for light_range in helper.light_ranges:
			if light_range[0] <= trip_dist <= light_range[1]:
				at_light = True
				break
		if at_light:
			diffs.append(-700)
			continue

		total += 1
		diff = df[column_name][idx] - df[y_feature][idx]
		diffs.append(diff)
		if accuracy_bounds['lb'] <= diff <= accuracy_bounds['ub']:
			correct += 1
	return correct, total, diffs

def predict(df):
	df_results = df.copy()
	runStart = time.time()
	maxRuntime = 0
	for ind in df.index:
		st = time.time()
		# print('ind: {}'.format(ind))
		trip_dist = df['trip_dist'][ind]
		if util.at_stop(trip_dist) >= 0:
			trip_dist_pred, dwell = predictDwell(df.loc[ind])
		else:
			trip_dist_pred, dwell = predictLoc(df.loc[ind])
		dist_increase_pred = trip_dist_pred - trip_dist
		diff = dist_increase_pred - df_results['dist_increase'][ind]
		df_results.loc[ind,'dist_increase_pred'] = dist_increase_pred
		df_results.loc[ind,'diff'] = diff
		et = time.time()
		if maxRuntime < (et-st):
			maxRuntime = et-st
	runEnd = time.time()
	return df_results, (runEnd - runStart) / len(df.index), maxRuntime

def predictLoc(row):
	# print('predictLoc')
	tod = row['tod']
	speed = row['speed']
	trip_dist = row['trip_dist']
	segment = row['segment']
	time_increase = row['time_increase']
	travel_time = row['travel_time']
	if type(loc_model) is list:
		segment_speed = loc_model[int(row['tod'])][int(row['segment'])]
		dist_increase_pred = segment_speed*time_increase
	else:
		data = [[row[x] for x in util.loc_features]]
		X_test = pd.DataFrame(data,columns=util.loc_features)
		Y_pred = loc_model.predict(X_test)
		dist_increase_pred = Y_pred[0]
	trip_dist_pred = trip_dist + max(0.0, dist_increase_pred)
	stop = util.at_stop(trip_dist_pred)
	if stop >= 0 and stop != util.at_stop(trip_dist):
		new_row = row.copy()
		new_row.at['trip_dist'] = trip_dist_pred
		new_row.at['stop'] = stop
		new_row.at['segment'] = helper.selected_stops[stop]['stop_segment']
		return predictDwell(new_row)
		# dwell_pred = predictDwell(new_row)
		# return [trip_dist_pred, dwell_pred]
	else:
		return [trip_dist_pred, 0]

def predictDwell(row):
	trip_dist = row['trip_dist']
	tod = row['tod']
	segment = row['segment']
	time_increase = row['time_increase']
	stop = row['stop']
	if segment < 0:
		print("WARNING: not in a segment: row:{}".format(row))
	# if stop < 0:
	# 	print("WARNING: not a stop. row:{}".format(row))
	if type(dwell_model) is list:
		dwell_pred = dwell_model[int(tod)][int(stop)]
	else:
		data = [[row[x] for x in util.dwell_features]]
		X_test = pd.DataFrame(data,columns=util.dwell_features)
		Y_pred = dwell_model.predict(X_test)
		dwell_pred = Y_pred[0]
	dwell_pred = max(0.0, dwell_pred)
	if dwell_pred >= time_increase:
		return [trip_dist, dwell_pred-time_increase]
	else:
		new_row = row.copy()
		new_row.at['time_increase'] = time_increase-dwell_pred
		return predictLoc(new_row)

def loadModel(filename):
	model = ''
	if 'mean' in filename:
		with open(models_dir / filename, 'r') as f:
			model = json.load(f)
	else:
		with open(models_dir / filename, 'rb') as f:
			model = pickle.load(f)
	return model

if __name__ == '__main__':
	args = util.experiment_args("Evaluate the combined estimators on held-out logs.", training=False)
	directory = args.log_dir
	results_dir = args.output_dir / "results"
	results_dir.mkdir(parents=True, exist_ok=True)
	models_dir = args.output_dir / "models"

	data_df = util.readFiles(directory)
	data_df = util.cleanData(data_df)
	data_df = util.replaceOccu(data_df)
	data_df_new = addColumns(data_df)
	data_df_new = addHeadway(data_df_new)
	data_df_new = util.cleanIntersectionData(data_df_new)
	data_df_new = util.cleanLowQualityData(data_df_new)
	no_segments = len(data_df_new[data_df_new['segment']<0].index)
	if no_segments > 0:
		print("WARNING: no_segment_rows = {}".format(no_segments))
	print("total_len:{} valid_len:{}".format(len(data_df),len(data_df_new)))
	print("vin_trips:{}".format(len(data_df_new['vin_trip'].unique())))

	if data_df_new.empty:
		raise ValueError('No observations remain for evaluation after filtering.')
	summaries = []
	for model in ['svr','mlp','mean']:
		loc_model = loadModel('loc-'+model+'.model')
		dwell_model = loadModel('dwell-'+model+'.model')
		df_results, average_runtime, max_runtime = predict(data_df_new)
		correct, total, _ = get_correct_predictions(df_results,'dist_increase_pred')
		resultfile = results_dir / f'data_result_{model}.csv'
		df_results.to_csv(resultfile, index=False)

		errors = df_results["diff"]
		mean = errors.mean()
		std = errors.std()
		half_width = student_t.ppf(0.975, len(errors) - 1) * errors.sem()
		summaries.append({
		    "model": model, "rows": len(errors), "mean_m": mean, "std_m": std,
		    "ci95_lower_m": mean - half_width, "ci95_upper_m": mean + half_width,
		    "within_20m_fraction": correct / total if total else float("nan"),
		    "within_20m_rows": total,
		    "average_runtime_ms": 1000 * average_runtime,
		    "max_runtime_ms": 1000 * max_runtime,
		})
	summary = pd.DataFrame(summaries)
	summary.to_csv(results_dir / "comparison.csv", index=False)
	print(summary.to_string(index=False))
