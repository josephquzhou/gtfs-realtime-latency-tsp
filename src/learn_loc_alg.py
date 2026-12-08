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

output_data_file = 'data_loc_features.csv'
output_test_svr = 'data_test_loc_svr.csv'
output_test_mlp = 'data_test_loc_mlp.csv'
output_test_mean = 'data_test_loc_mean.csv'
smoke_test = False
data_df = ''
data_df_new = ''
mean_features = []
y_feature = 'dist_increase'
accuracy_bounds = {'lb':-20,'ub':20}
trip_dist_max = 0
df_results = ''
mlp_grid = ''
svr_grid = ''
speed_means = []
debug_data = ''

def addColumns(df):
	df_new = pd.DataFrame(data=None,columns=df.columns)
	df_new.loc[:,'time_increase'] = [0.0]*len(df_new.index)
	df_new.loc[:,'dist_increase'] = [0.0]*len(df_new.index)
	df_new.loc[:,'speed'] = [0.0]*len(df_new.index)
	df_new.loc[:,'segment'] = [-1]*len(df_new.index)
	df_new.loc[:,'travel_time'] = [0.0]*len(df_new.index)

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
				tod_increase = (df2['tod'][ind] - prev_tod)*3600.0
				travel_time = (df2['tod'][ind] - travel_start)*3600.0
				if tod_increase <= 0:
					print('WARNING: tod_increase={}\ndf2:{}'.format(
						tod_increase, df2.loc[ind].to_string()))
					continue
				trip_increase = max(0, df2['trip_dist'][ind] - prev_trip_dist)
				speed = trip_increase/tod_increase
				prev_row = len(df_new) - 1
				if prev_row >= trip_start:
					df_new.at[prev_row, 'time_increase'] = tod_increase
					df_new.at[prev_row, 'dist_increase'] = trip_increase
				df_new.loc[len(df_new)] = list(df2.loc[ind]) + [0,0,speed,segment,travel_time]
			prev_tod = df2['tod'][ind]
			prev_trip_dist = df2['trip_dist'][ind]
		# remove the last row
		if len(df_new) > trip_start:
			df_new = df_new.iloc[:-1].copy()
	return df_new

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

def learn_svr_reg(df_train, df_test, x_features, column_name):
	global df_results,svr_grid,debug_data
	X_train, y_train, X_test = util.get_X_y(df_train,df_test,x_features,[y_feature])
	svr_model = Pipeline([
		('scaler', preprocessing.MinMaxScaler()),
		('regressor',SVR())
		])
	param_grid = {
		'regressor__kernel': ['rbf','sigmoid'],
		'regressor__C': [50, 100, 500, 700],
		'regressor__epsilon': [5, 10, 20],
		'regressor__gamma': ['scale','auto'],
	}
	svr_grid = GridSearchCV(svr_model, util.training_grid(param_grid, smoke_test), cv=5)
	svr_grid.fit(X_train,y_train.values.ravel())
	best_params = svr_grid.best_params_
	print(best_params)
	# model.fit(X_train,y_train.values.ravel())
	debug_data = X_test
	Y_pred = svr_grid.predict(X_test)
	df_test_results = df_test.copy()
	df_test_results.loc[:, column_name] = Y_pred
	df_test_results = constraint_correction(df_test_results,column_name)
	correct, total, diffs = get_correct_predictions(df_test_results,column_name)
	df_test_results['diff'] = diffs
	# df_test_results = df_test_results[df_test_results['diff'] != -600]
	# df_test_results = df_test_results[df_test_results['diff'] != -700]
	df_test_results.to_csv(results_dir / output_test_svr, index=False)
	util.print_results('loc_svr_reg',correct/total,df_test_results,x_features)
	df_results = df_test_results
	return correct, total

def learn_mlp_reg(df_train, df_test, x_features, column_name):
	global mlp_grid
	X_train, y_train, X_test = util.get_X_y(df_train,df_test,x_features,[y_feature])
	mlp_model = Pipeline([
		('scaler', preprocessing.MinMaxScaler()),
		('regressor',MLPRegressor())
		])
	param_grid = {
		'regressor__hidden_layer_sizes': [(40,),(40,20)],
		'regressor__max_iter': [6000],
		'regressor__batch_size': [10],
		'regressor__random_state': [1014],
		'regressor__activation': ['tanh', 'relu'],
		'regressor__solver': ['sgd', 'adam'],
		'regressor__alpha': [0.0001, 0.05],
		'regressor__learning_rate': ['constant','adaptive'],
	}

	mlp_grid = GridSearchCV(mlp_model, util.training_grid(param_grid, smoke_test), cv=5)
	mlp_grid.fit(X_train,y_train.values.ravel())
	best_model = mlp_grid.best_estimator_
	best_params = mlp_grid.best_params_
	print(best_params)
	Y_pred = mlp_grid.predict(X_test)
	# Y_pred = mlp_model.predict(X_test)
	df_test_results = df_test.copy()
	df_test_results.loc[:, column_name] = Y_pred
	df_test_results = constraint_correction(df_test_results,column_name)
	correct, total, diffs = get_correct_predictions(df_test_results,column_name)
	df_test_results['diff'] = diffs
	# df_test_results = df_test_results[df_test_results['diff'] != -600]
	# df_test_results = df_test_results[df_test_results['diff'] != -700]
	df_test_results.to_csv(results_dir / output_test_mlp, index=False)
	util.print_results('loc_mlp_reg',correct/total,df_test_results,x_features)
	return correct, total

def learn_mean_reg(df_train, df_test, x_features, column_name):
	global speed_means
	num_buckets = len(helper.segments)
	for i in range(24):
		df1 = df_train[(df_train["tod"] >= i) & (df_train["tod"] < i+1)]
		means = [0]*num_buckets
		for i in range(num_buckets):
			m = df1[df1["segment"] == i]["speed"].mean()
			if m > 0:
				means[i] = m
		speed_means.append(means)
	df_test_results = df_test.copy()
	for idx in df_test_results.index:
		my_speed = speed_means[int(df_test_results['tod'][idx])][int(df_test_results['segment'][idx])]
		# note: loc will add a new column
		df_test_results.loc[idx,column_name] = df_test_results['time_increase'][idx]*my_speed
	df_test_results = constraint_correction(df_test_results,column_name)
	correct, total, diffs = get_correct_predictions(df_test_results,column_name)
	df_test_results['diff'] = diffs
	# df_test_results = df_test_results[df_test_results['diff'] != -600]
	# df_test_results = df_test_results[df_test_results['diff'] != -700]
	df_test_results.to_csv(results_dir / output_test_mean, index=False)
	util.print_results('loc_mean_reg',correct/total,df_test_results,x_features)
	return correct, total

def learn(df_train, df_test):
	correct, total = learn_svr_reg(df_train, df_test, util.loc_features, y_feature+'_pred')
	correct, total = learn_mlp_reg(df_train, df_test, util.loc_features, y_feature+'_pred')
	correct, total = learn_mean_reg(df_train, df_test, mean_features, y_feature+'_pred')
	svr_pred = correct/total
	return [svr_pred]

def save_model():
	if svr_grid:
		with (models_dir / 'loc-svr.model').open('wb') as model_file:
			pickle.dump(svr_grid, model_file)
	if mlp_grid:
		with (models_dir / 'loc-mlp.model').open('wb') as model_file:
			pickle.dump(mlp_grid, model_file)
	if speed_means:
		with (models_dir / 'loc-mean.model').open('w') as meanfile:
			json.dump(speed_means,meanfile)

if __name__ == '__main__':
	args = util.experiment_args("Train vehicle location models.", training=True)
	smoke_test = args.smoke_test
	directory = args.log_dir
	results_dir = args.output_dir / "results"
	results_dir.mkdir(parents=True, exist_ok=True)
	models_dir = args.output_dir / "models"
	models_dir.mkdir(parents=True, exist_ok=True)

	data_df = util.readFiles(directory)
	data_df = util.drop_column(data_df,'occu')
	data_df = util.cleanData(data_df)
	data_df_new = addColumns(data_df)
	print(len(data_df_new.index))
	data_df_new = util.cleanIntersectionData(data_df_new)
	print(len(data_df_new.index))
	data_df_new = util.cleanStopData(data_df_new)
	print(len(data_df_new.index))
	data_df_new = util.cleanLowQualityData(data_df_new)
	print(len(data_df_new.index))
	no_segments = len(data_df_new[data_df_new['segment']<0].index)
	if no_segments > 0:
		print("WARNING: no_segment_rows = {}".format(no_segments))
	print("total_len:{} valid_len:{}".format(len(data_df),len(data_df_new)))
	print("vin_trips:{}".format(len(data_df_new['vin_trip'].unique())))

	df_train, df_test = util.training_split(data_df_new)
	predictions = learn(df_train,df_test)

	data_df_new.to_csv(results_dir / output_data_file, index=False)
	save_model()
