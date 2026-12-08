import json
import pickle
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.model_selection import GridSearchCV
from sklearn import preprocessing
from sklearn.svm import SVR
from sklearn.pipeline import Pipeline
import helper
import util

output_data_file = 'data_dwell_features.csv'
output_test_svr = 'data_test_dwell_svr.csv'
output_test_mlp = 'data_test_dwell_mlp.csv'
output_test_mean = 'data_test_dwell_mean.csv'

smoke_test = False

data_df = ''
data_df_new = ''
mean_features = []
y_feature = 'rem_dwell'
accuracy_bounds = {'lb':-3,'ub':3}
df_results = ''
dwell_times = {}
svr_grid = ''
mlp_grid = ''
dwell_means = []

# set rem_dwell = 2 for all buses that don't stop
def handleNoDwell(df):
	global dwell_times
	df_new = pd.DataFrame(data=None,columns=df.columns)
	for stop_id in dwell_times.keys():
		stop_range = dwell_times[stop_id]['stop_range']
		for vin_trip in df['vin_trip'].unique():
			headway_tod = dwell_times[stop_id]['headway_tod']
			df2 = df[(df['vin_trip']==vin_trip)].copy()
			df2=df2.sort_values(by=['trip_dist'])
			# df2=df2.reset_index(drop=True)
			prev_stop_tod = -1
			stop_tod = -1
			stop_ind = -1
			after_stop_tod = -1
			dwell = 0
			for ind in df2.index:
				trip_dist = df2['trip_dist'][ind]
				tod = df2['tod'][ind]
				# print("vin_trip: {} ind: {} trip_dist: {} tod: {}".format(
				# 	vin_trip,ind,trip_dist,df2['tod'][ind]))
				if trip_dist < stop_range[0]:
					prev_stop_tod = tod
				elif stop_range[0] <= trip_dist <= stop_range[1]:
					stop_tod = tod
					dwell = df2['rem_dwell'][ind]
					if headway_tod > 0:
						cond1 = (df['tod'] == tod)
						cond2 = (df['vin_trip'] == vin_trip)
						df.loc[cond1&cond2, 'headway'] = max(0,(tod-headway_tod)*3600.0)
				else:
					after_stop_tod = tod
					break
			if stop_tod == -1:
				if prev_stop_tod == -1:
					# for some vin_trip may miss the first bus stop
					print("JJJJ stop_id: {} prev stop after inds: [{} {} {}]".format(
						stop_id,prev_stop_tod,stop_tod,after_stop_tod))
					print("vin_trip: {} trip_dist: {}".format(
						vin_trip,trip_dist))
					continue
				dwell = 2
				cond1 = (df['tod'] == prev_stop_tod)
				cond2 = (df['vin_trip'] == vin_trip)
				df.loc[cond1&cond2, 'rem_dwell'] = dwell
				df.loc[cond1&cond2, 'stop'] = stop_id
				df.loc[cond1&cond2, 'segment'] = dwell_times[stop_id]['stop_segment']
				if headway_tod > 0:
					df.loc[cond1&cond2, 'headway'] = max(0,(prev_stop_tod-headway_tod)*3600.0)
				dwell_times[stop_id]['headway_tod'] = prev_stop_tod
			else:
				dwell_times[stop_id]['headway_tod'] = stop_tod
			dwell_times[stop_id]['dwell_times'].append(dwell)
	for stop_id in dwell_times:
		dwell_time_list = dwell_times[stop_id]['dwell_times']
		if dwell_time_list:
			dwell_times[stop_id]['avg_dwell'] = sum(dwell_time_list)/len(dwell_time_list)
	return df

def addColumns(df):
	df_new = pd.DataFrame(data=None,columns=df.columns)
	df_new.loc[:,'time_increase'] = [0.0]*len(df_new.index)
	df_new.loc[:,'dist_increase'] = [0.0]*len(df_new.index)
	df_new.loc[:,'speed'] = [0.0]*len(df_new.index)
	df_new.loc[:,'segment'] = [-1]*len(df_new.index)
	df_new.loc[:,'travel_time'] = [0.0]*len(df_new.index)
	df_new.loc[:,'rem_dwell'] = [0.0]*len(df_new.index)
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
		stop_started = False
		cur_stop_id = -1
		stop_inds = []
		for ind in df2.index:
			trip_dist = df2['trip_dist'][ind]
			segment = util.get_segment(trip_dist)
			# don't store the first and the last row due incomplete data (e.g. speed, time_increase, or dist_increase)
			if prev_tod == '':
				travel_start = df2['tod'][ind]
				# data_df_new.loc[len(data_df_new)] = list(df2.iloc[ind]) + [0,0,0,segment,0,0.0]
			else:
				tod_increase = (df2['tod'][ind] - prev_tod)*3600.0
				travel_time = (df2['tod'][ind] - travel_start)*3600.0
				if tod_increase <= 0:
					print('JJJJ Warning: tod_increase={}\ndf2:{}'.format(
						tod_increase, df2.loc[ind].to_string()))
					continue
				trip_increase = max(0, df2['trip_dist'][ind] - prev_trip_dist)
				speed = trip_increase/tod_increase
				prev_row = len(df_new) - 1
				if prev_row >= trip_start:
					df_new.at[prev_row, 'time_increase'] = tod_increase
					df_new.at[prev_row, 'dist_increase'] = trip_increase
				df_new.loc[len(df_new)] = list(df2.loc[ind]) + [0,0,speed,segment,travel_time,0.0,-1,0]
			prev_tod = df2['tod'][ind]
			prev_trip_dist = df2['trip_dist'][ind]

			stop_id = util.at_stop(df2['trip_dist'][ind])
			stopped = (stop_id >= 0)
			if len(df_new) == trip_start:
				continue
			if not stop_started and stopped:
				stop_start = df2['tod'][ind]
				stop_started = True
				cur_stop_id = stop_id
				stop_inds.append(len(df_new)-1)
			elif stop_started and not stopped:
				stop_end = df2['tod'][ind]
				stop_started = False
				# dwell_times[cur_stop_id]['dwell_times'].append((stop_end-stop_start)*3600)
				set_rem_dwell(df_new,stop_end,stop_inds,cur_stop_id)
				cur_stop_id = -1
				stop_inds = []
			elif stopped:
				stop_inds.append(len(df_new)-1)

		# remove the last row
		if len(df_new) > trip_start:
			df_new = df_new.iloc[:-1].copy()

	return df_new

def set_rem_dwell(df_new,stop_end,stop_inds,stop_id):
	for ind in stop_inds:
		stop_start = df_new['tod'][ind]
		df_new.at[ind, 'rem_dwell'] = (stop_end-stop_start)*3600.0
		df_new.at[ind, 'stop'] = stop_id

def constraint_correction(df, column_name):
	for idx in df.index:
		# filter1: negative values
		if df[column_name][idx] < 0:
			df.at[idx,column_name] = 0
		# filter2: unreasonable dist_increase (max_speed = 20)
		# time_increase = df['time_increase'][idx]
		# if df[column_name][idx] > time_increase * 20:
		# 	df.at[idx,column_name] = time_increase * 20
	return df

def get_correct_predictions(df, column_name):
	total = 0
	correct = 0
	diffs = []
	for idx in df.index:
		total += 1
		diff = df[column_name][idx] - df[y_feature][idx]
		diffs.append(diff)
		if accuracy_bounds['lb'] <= diff <= accuracy_bounds['ub']:
			correct += 1
	return correct, total, diffs

def learn_svr_reg(df_train, df_test, x_features, column_name):
	global df_results,svr_grid
	X_train, y_train, X_test = util.get_X_y(df_train,df_test,x_features,[y_feature])
	model_svr = Pipeline([
		('scaler', preprocessing.MinMaxScaler()),
		('regressor',SVR())
		])
	param_grid = {
		'regressor__kernel': ['rbf','sigmoid'],
		'regressor__C': [100, 500, 700, 1000],
		'regressor__epsilon': [1, 2, 5],
		'regressor__gamma': ['scale','auto'],
	}
	svr_grid = GridSearchCV(model_svr, util.training_grid(param_grid, smoke_test), cv=5)
	svr_grid.fit(X_train,y_train.values.ravel())
	best_params = svr_grid.best_params_
	print(best_params)
	Y_pred = svr_grid.predict(X_test)
	df_test_results = df_test.copy()
	df_test_results.loc[:, column_name] = Y_pred
	df_test_results = constraint_correction(df_test_results,column_name)
	correct, total, diffs = get_correct_predictions(df_test_results,column_name)
	df_test_results['diff'] = diffs
	df_test_results.to_csv(results_dir / output_test_svr, index=False)
	util.print_results('dwell_svr_reg',correct/total,df_test_results,x_features)
	df_results = df_test_results
	return correct, total

def learn_mlp_reg(df_train, df_test, x_features, column_name):
	global mlp_grid
	X_train, y_train, X_test = util.get_X_y(df_train,df_test,x_features,[y_feature])
	model_mlp = Pipeline([
		('scaler', preprocessing.MinMaxScaler()),
		('regressor',MLPRegressor())
		])
	param_grid = {
		'regressor__hidden_layer_sizes': [(40,),(40,20)],
		'regressor__max_iter': [5000],
		'regressor__batch_size': [10],
		'regressor__random_state': [1014],
		'regressor__activation': ['tanh', 'relu'],
		'regressor__solver': ['sgd', 'adam'],
		'regressor__alpha': [0.0001, 0.05],
		'regressor__learning_rate': ['constant','adaptive'],
	}
	mlp_grid = GridSearchCV(model_mlp, util.training_grid(param_grid, smoke_test), cv=5)
	mlp_grid.fit(X_train,y_train.values.ravel())
	best_params = mlp_grid.best_params_
	print(best_params)
	Y_pred = mlp_grid.predict(X_test)
	df_test_results = df_test.copy()
	df_test_results.loc[:, column_name] = Y_pred
	df_test_results = constraint_correction(df_test_results,column_name)
	correct, total, diffs = get_correct_predictions(df_test_results,column_name)
	df_test_results['diff'] = diffs
	df_test_results.to_csv(results_dir / output_test_mlp, index=False)
	util.print_results('dwell_mlp_reg',correct/total,df_test_results,x_features)
	return correct, total

def learn_mean_reg(df_train, df_test, x_features, column_name):
	global dwell_means
	dist_interval = 100.0
	num_buckets = len(helper.selected_stops)
	for i in range(24):
		df1 = df_train[(df_train["tod"] >= i) & (df_train["tod"] < i+1)]
		means = [0]*num_buckets
		for j in range(num_buckets):
			m = df1[df1["stop"] == j]["rem_dwell"].mean()
			if pd.notna(m):
				means[j] = m
		dwell_means.append(means)
	# print(speed_means)
	df_test_results = df_test.copy()
	for idx in df_test_results.index:
		my_dwell = dwell_means[int(df_test_results['tod'][idx])][int(df_test_results['stop'][idx])]
		# note: loc will add a new column
		df_test_results.loc[idx,column_name] = my_dwell
	df_test_results = constraint_correction(df_test_results,column_name)
	correct, total, diffs = get_correct_predictions(df_test_results,column_name)
	df_test_results['diff'] = diffs
	df_test_results.to_csv(results_dir / output_test_mean, index=False)
	util.print_results('dwell_mean_reg',correct/total,df_test_results,x_features)
	return correct, total

def learn(df_train, df_test):
	correct, total = learn_svr_reg(df_train, df_test, util.dwell_features, y_feature+'_pred')
	correct, total = learn_mlp_reg(df_train, df_test, util.dwell_features, y_feature+'_pred')
	correct, total = learn_mean_reg(df_train, df_test, mean_features, y_feature+'_pred')
	svr_pred = correct/total
	return [svr_pred]

def initStopDict():
	global dwell_times
	for stop_id in helper.selected_stops:
		dwell_times[stop_id] = helper.selected_stops[stop_id].copy()
		dwell_times[stop_id]['dwell_times'] = []
		dwell_times[stop_id]['headway_tod'] = 0

def save_model():
	if svr_grid:
		with (models_dir / 'dwell-svr.model').open('wb') as model_file:
			pickle.dump(svr_grid, model_file)
	if mlp_grid:
		with (models_dir / 'dwell-mlp.model').open('wb') as model_file:
			pickle.dump(mlp_grid, model_file)
	if dwell_means:
		with (models_dir / 'dwell-mean.model').open('w') as meanfile:
			json.dump(dwell_means,meanfile)

if __name__ == '__main__':
	args = util.experiment_args("Train remaining dwell-time models.", training=True)
	smoke_test = args.smoke_test
	directory = args.log_dir
	results_dir = args.output_dir / "results"
	results_dir.mkdir(parents=True, exist_ok=True)
	models_dir = args.output_dir / "models"
	models_dir.mkdir(parents=True, exist_ok=True)

	data_df = util.readFiles(directory)
	data_df = util.cleanData(data_df)
	initStopDict()
	data_df = util.replaceOccu(data_df)
	data_df_new = addColumns(data_df)
	data_df_new = handleNoDwell(data_df_new)
	data_df_new = data_df_new[data_df_new['rem_dwell']>0]
	data_df_new = data_df_new[data_df_new['headway']>0]
	data_df_new = util.cleanLowQualityData(data_df_new)
	no_segments = len(data_df_new[data_df_new['segment']<0].index)
	if no_segments > 0:
		print("WARNING: no_segment_rows = {}".format(no_segments))
	print("total_len:{} valid_len:{}".format(len(data_df),len(data_df_new)))
	print("vin_trips:{}".format(len(data_df_new['vin_trip'].unique())))

	df_train, df_test = util.training_split(data_df_new)
	predictions = learn(df_train,df_test)

	data_df_new.to_csv(results_dir / output_data_file, index=False)
	save_model()
