from argparse import ArgumentParser
from pathlib import Path

import bz2
import math
import os

from dateutil import parser
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


bucket_size = 1
seen_messages = set()
keys = {'tod':[],'vin':[],'route_id':[],'trip_id':[],'message_time':[],'server_time':[],'latency':[],'update_interval':[]}
data_df = pd.DataFrame(keys)
route_stops = {}

route_buckets = {}  # route_id: {buck1: {'latency': [],'intv': []}}

def readFiles(directory):
	for filename in sorted(os.listdir(directory)):
		if 'gtfslatency' in filename:
			print ('Reading file: {}'.format(filename))
			if filename.endswith('.bz2'):
				with bz2.BZ2File(os.path.join(directory, filename), 'r') as fh:
					readData(filename,fh,True)
			else:
				with open(os.path.join(directory, filename), 'r') as fh:
					readData(filename,fh,False)
	print("route_stops: {}".format(route_stops))

def readData(filename,fh,encoding):
	for l in fh:
		if encoding:
			l = str(l,encoding='utf-8')
		if "New Trip" in l and "route: " in l and "numStops: " in l:
			readRouteStops(l)
			continue
		valid_entry = True;
		for key in keys:
			if key == 'tod':
				continue
			if not key in l:
				valid_entry = False
				break
		if valid_entry:
			try:
				vin = l.split('vin:')[1].strip().split(',')[0]
				route_id = l.split('route_id:')[1].strip().split(',')[0]
				trip_id = int(l.split('trip_id:')[1].strip().split(',')[0])
				message_time = l.split('message_time:')[1].strip().split(',')[0]
				server_time = l.split('server_time:')[1].strip().split(',')[0]
				latency = float(l.split('latency:')[1].strip().split(',')[0])
				update_interval = float(l.split('update_interval:')[1].strip().split(',')[0])
				if latency >= 100 or update_interval >= 100:
					continue
				dt = parser.parse(message_time)
				message_key = (route_id, vin, trip_id, dt)
				tod_float = dt.hour+dt.minute/60.0+dt.second/3600.0
				if message_key not in seen_messages:
					data_df.loc[len(data_df)] = [tod_float,vin,route_id,trip_id,message_time,server_time,latency,update_interval]
					seen_messages.add(message_key)
					if route_id not in route_buckets:
						route_buckets[route_id] = [[] for _ in range(24)]
					bucket_index = math.floor(tod_float/bucket_size)
					route_buckets[route_id][bucket_index].append((latency,update_interval))
			except Exception as e:
				print("exception: {} line:{}".format(e, l))

def readRouteStops(line):
	global route_stops
	route = line.split('route: ')[1].split(' ')[0]
	numStops = int(line.split('numStops: ')[1])
	if not route in route_stops:
		route_stops[route] = [numStops]
	else:
		route_stops[route].append(numStops)

def getRouteAvgStops(route_id):
	avg_stops = 0
	if route_id in route_stops:
		avg_stops = float(sum(route_stops[route_id])/len(route_stops[route_id]))
	return avg_stops

def writeFiles(output):

	df_keys = {'route_id':[],'tod':[],'num_latency':[],'latency':[],'num_intv':[],'intv':[]}
	route_buckets_df = pd.DataFrame(df_keys)
	for route in route_buckets:
		for bucket_index in range(len(route_buckets[route])):
			tod = bucket_index*bucket_size
			data_list = route_buckets[route][bucket_index]
			if len(data_list) < 10:
				continue
			latency_list = []
			intv_list = []
			for latency, update_interval in data_list:
				latency_list.append(latency)
				intv_list.append(update_interval)
			latency_mean = sum(latency_list)/len(latency_list)
			intv_mean = sum(intv_list)/len(intv_list)
			route_buckets_df.loc[len(route_buckets_df)] = [route,tod,len(latency_list),latency_mean,len(intv_list),intv_mean]
	route_buckets_df.to_csv(output+'.csv', index=False)

def save_model_summary(df_model,output_file):
	writer = pd.ExcelWriter(output_file, engine='xlsxwriter',
		engine_kwargs={'options': {'strings_to_formulas': False, 'strings_to_urls': False}})
	sheetname = 'data'
	df_model.to_excel(writer, sheet_name=sheetname)
	workbook = writer.book
	worksheet = writer.sheets[sheetname]
	chart = workbook.add_chart({'type': 'scatter'})
	(max_row, _) = df_model.shape
	chart.add_series({
		"categories": "=\'%s\'!$B$2:$B$%d"%(sheetname, max_row + 1),
		"values": "=\'%s\'!$H$2:$H$%d"%(sheetname, max_row + 1)
		})
	chart.set_x_axis({
		'name_font': {'size': 14, 'bold': True},
		'num_font':  {'size': 14},
		'crossing': 0,
		'name': "Time of Day"
	})
	chart.set_y_axis({
		'name_font': {'size': 14, 'bold': True},
		'num_font':  {'size': 14},
		'crossing': 0,
		'name': "Latency"
		})
	worksheet.insert_chart('J4', chart, {'x_scale': 2, 'y_scale': 1.5})
	writer.close()

if __name__ == "__main__":
	args_parser = ArgumentParser(description="Summarize GTFS feed latency and update intervals.")
	args_parser.add_argument("log_dir", type=Path)
	args_parser.add_argument("--output-dir", type=Path, default=Path("data/latency"))
	args = args_parser.parse_args()
	args.output_dir.mkdir(parents=True, exist_ok=True)
	output = str(args.output_dir / "latency")
	readFiles(args.log_dir)
	if data_df.empty:
		raise ValueError(f"No valid gtfslatency observations found in {args.log_dir}")
	save_model_summary(data_df,output+'.xlsx')

	routes = data_df['route_id'].unique()
	for route_id in routes:
		data_df_new = data_df[data_df['route_id']==route_id]
		num_stops = getRouteAvgStops(route_id)
		latency_mean = data_df_new[data_df_new['latency']<100]['latency'].mean()
		latency_std = data_df_new[data_df_new['latency']<100]['latency'].std()
		latency_size = len(data_df_new[data_df_new['latency']<100].index)
		intv_mean = data_df_new[data_df_new['update_interval']<100]['update_interval'].mean()
		intv_std = data_df_new[data_df_new['update_interval']<100]['update_interval'].std()
		intv_size = len(data_df_new[data_df_new['update_interval']<100]['update_interval'].index)
		print("route:{} stops:{:.0f} latency:({:.1f}, {:.1f}, {}), update_interval:({:.1f}, {:.1f}, {})".format(
			route_id,num_stops,latency_mean,latency_std,latency_size,intv_mean,intv_std,intv_size))
	data_df.plot(x='tod',y='update_interval',kind='scatter')

	writeFiles(output)
	plt.savefig(output + '_update_intervals.png', dpi=150, bbox_inches='tight')
