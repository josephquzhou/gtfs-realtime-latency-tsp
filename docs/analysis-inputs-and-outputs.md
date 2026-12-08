# Analysis inputs and outputs

Use MBTA vehicle logs to train and evaluate the location and dwell estimators. Use feed-latency logs to measure reporting delays and update intervals by route. See the [README](../README.md#run-with-archived-data) for the commands.

## MBTA vehicle logs

Keep training and held-out evaluation logs in separate directories. The scripts read UTF-8 text and bzip2-compressed files with `mldata.log` in the filename, in filename order. The selected route determines which shape and study section the scripts use.

| Route | GTFS shape ID | Study area |
| --- | --- | --- |
| 66 | `660250` | Brookline |
| 215 | `2150160` | Quincy |

Each observation begins with its calendar date and includes these fields.

| Field | Meaning |
| --- | --- |
| Date prefix | Groups observations with `vin` and `trip_id` |
| `shape_id` | GTFS shape ID |
| `vin`, `trip_id` | Vehicle and trip identifiers |
| `curr_stop_seq` | Current stop sequence |
| `tod` | Time of day in fractional hours |
| `trip_dist` | Distance along the shape in meters |
| `occu` | GTFS Realtime occupancy status |

The fields are comma-delimited. The archived occupancy field can be followed by another field separated by a space. This synthetic line shows the format.

```text
2025-01-06 09:00:00 mldata INFO shape_id:660250, vin:synthetic-0, trip_id:1000, curr_stop_seq:1, tod:9.0, trip_dist:2607.405, occu:MANY_SEATS_AVAILABLE current_status:IN_TRANSIT_TO,
```

Use the same distance origin as the [study geometry](../src/helper.py). Include observations on both sides of each stop to prepare dwell training data.

## Training and evaluation

- **Location estimator** uses time of day, speed, distance along the trip, road segment, travel time, and the time until the next observation. That interval simulates the prediction horizon. The target is the distance traveled between the two observations.
- **Dwell estimator** uses time of day, speed, distance along the trip, road segment, travel time, occupancy, stop ID, and headway. The target is the time remaining in the stop area.
- **Data split** reserves the last 20% of prepared training rows for internal evaluation. Five-fold grid search runs on the preceding rows. The combined evaluator uses a separate directory of held-out logs.

The combined evaluation writes `results/comparison.csv` and per-model prediction CSVs. Signed position error is predicted displacement minus observed displacement. A positive error means the model placed the bus farther along the route.

| Metric | Interpretation |
| --- | --- |
| `rows` | Number of evaluated observations |
| `mean_m`, `std_m` | Mean signed error and sample standard deviation, in meters |
| `ci95_lower_m`, `ci95_upper_m` | Bounds of a two-sided 95% Student's t confidence interval for the mean signed error |
| `within_20m_fraction`, `within_20m_rows` | Fraction of predictions within ±20 m and its denominator. This metric excludes observations at stops and intersections |
| `average_runtime_ms`, `max_runtime_ms` | Average and maximum evaluation runtime per observation, in milliseconds |

The plots use signed errors from the per-model predictions. The scikit-learn checkpoints use pickle. Use checkpoints from your own trusted training environment.

## Feed-latency logs

Pass a directory containing filenames with `gtfslatency`. Each observation includes `vin`, `route_id`, `trip_id`, `message_time`, `server_time`, `latency`, and `update_interval`. Use ISO-format timestamps and provide both timing measurements in seconds. An optional trip-start record can supply a stop count, as in `New Trip route: 66 numStops: 2`.

| Output | Contents |
| --- | --- |
| `latency.xlsx` | Observations after deduplication by route, vehicle, trip, and message timestamp |
| `latency.csv` | Hourly means by route for hours with at least 10 samples |
| `latency_update_intervals.png` | Update intervals plotted by time of day |

The analyzer filters out observations with either latency or update interval of 100 seconds or more. It uses the timing measurements supplied in the logs.
