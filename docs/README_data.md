# Inputs and evaluation

## MBTA vehicle logs

Pass a directory containing files with `mldata.log` in their filename. The reader accepts UTF-8 text and bzip2-compressed text. It reads files by filename and selects the paper's study segment for the requested route.

| Route | GTFS shape ID | Study area |
| --- | --- | --- |
| 66 | `660250` | Brookline |
| 215 | `2150160` | Quincy |

Each row starts with the service observation date and contains the fields below. Include observations on both sides of each stop when preparing dwell training data.

| Log field | Meaning |
| --- | --- |
| Date prefix | Calendar date used with vehicle and trip IDs to group observations |
| `shape_id` | GTFS shape ID |
| `vin`, `trip_id` | Vehicle and trip identifiers |
| `curr_stop_seq` | Current stop sequence |
| `tod` | Time of day in fractional hours |
| `trip_dist` | Distance in meters along the archived shape |
| `occu` | GTFS Realtime occupancy status |

The archived format expects comma-delimited fields and a space after the occupancy value before subsequent fields. The demo generates examples of the accepted format. Route-distance inputs should use the same distance origin as the study geometry in `src/helper.py`.

The location model uses time of day, observed speed, distance along the trip, road segment, travel time, and the interval to the next observation. The last interval is used to simulate a prediction horizon. Labels are the change in distance between consecutive observations. The dwell model also uses occupancy, stop ID, and headway. Its target is time remaining in the stop area. The archived training scripts reserve the last 20% of prepared rows for internal evaluation and run five-fold grid search on the preceding rows. The combined evaluator reads a separate directory of held-out logs.

`comparison.csv` summarizes signed errors in meters as predicted minus observed displacement. It reports the mean, sample standard deviation, and a two-sided 95% Student's t confidence interval for the mean. The within-20-meter metric reports its denominator separately because that calculation excludes observations at stops and intersections. The plots use the signed errors from the combined model output. Model files created by scikit-learn use pickle. Load model files generated in your own trusted training environment.

## Feed latency logs

Pass one directory containing files with `gtfslatency` in the filename. Each observation supplies `vin`, `route_id`, `trip_id`, `message_time`, `server_time`, `latency`, and `update_interval`. Timestamps use ISO format. Latency and update intervals are in seconds. An optional trip-start record uses the form `New Trip route: 66 numStops: 2`.

The XLSX workbook records observations after deduplicating by route, vehicle, trip, and message timestamp. The CSV reports hourly means per route for buckets with at least 10 samples. The archive filters observations with latency or update interval of at least 100 seconds. It uses the supplied latency and interval fields, so these inputs must already carry the timing measurements.
