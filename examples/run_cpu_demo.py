"""Run all research stages on generated MBTA-format logs."""

from argparse import ArgumentParser
from bz2 import open as bz2_open
from datetime import datetime, timedelta
from pathlib import Path
from random import Random
import subprocess
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "src"))

from helper import ROUTES


def write_fixture(directory, route, split):
    geometry = ROUTES[route]
    start, end = geometry["test_dists"]
    stops = [stop["stop_dist"] for stop in geometry["selected_stops"].values()]
    random = Random(2025 if split == "train" else 2026)
    day = datetime(2025, 1, 6 if split == "train" else 7, 9)
    directory.mkdir(parents=True, exist_ok=True)
    log_file = directory / ("mldata.log" if split == "train" else "mldata.log.1.bz2")
    open_log = open if split == "train" else bz2_open

    with open_log(log_file, "wt", encoding="utf-8") as movement, (
        directory / "gtfslatency.log"
    ).open("w", encoding="utf-8") as latency:
        latency.write(f"New Trip route: {route} numStops: {len(stops)}\n")
        trip_count = 8 if split == "train" else 3
        for trip in range(trip_count):
            timestamp = day + timedelta(minutes=6 * trip)
            position = start + 1
            stop_index = 0
            dwell_samples = 0
            interval = 5
            while position <= end:
                hour = timestamp.hour + timestamp.minute / 60 + timestamp.second / 3600
                trip_id = (1000 if split == "train" else 2000) + trip
                occupancy = ("MANY_SEATS_AVAILABLE", "FEW_SEATS_AVAILABLE")[trip % 2]
                movement.write(
                    f"{timestamp} mldata INFO shape_id:{geometry['shape_id']}, vin:synthetic-{trip}, "
                    f"trip_id:{trip_id}, curr_stop_seq:{stop_index + 1}, tod:{hour:.12f}, "
                    f"trip_dist:{position:.6f}, loc:(0.0, 0.0), occu:{occupancy} current_status:IN_TRANSIT_TO,\n"
                )
                delay = random.randint(3, 8)
                receipt = timestamp + timedelta(seconds=delay)
                latency.write(
                    f"{receipt} gtfslatency INFO vin:synthetic-{trip}, route_id:{route}, "
                    f"trip_id:{trip_id}, message_time:{timestamp.isoformat()}, "
                    f"server_time:{receipt.isoformat()}, latency:{delay}, update_interval:{interval}\n"
                )

                interval = random.randint(3, 6)
                timestamp += timedelta(seconds=interval)
                if dwell_samples:
                    dwell_samples -= 1
                    continue
                next_position = position + interval * random.uniform(3, 7)
                if stop_index < len(stops) and next_position >= stops[stop_index]:
                    position = stops[stop_index]
                    dwell_samples = random.randint(1, 3)
                    stop_index += 1
                else:
                    position = next_position


def run_demo(output_dir, route):
    train = output_dir / "fixture" / "train"
    test = output_dir / "fixture" / "test"
    write_fixture(train, route, "train")
    write_fixture(test, route, "test")
    source = PROJECT / "src"
    common = ["--route", route, "--output-dir", str(output_dir)]
    stages = [
        ["learn_loc_alg.py", str(train), *common, "--smoke-test"],
        ["learn_dwell_alg.py", str(train), *common, "--smoke-test"],
        ["modelTest.py", str(test), *common],
        ["plot_results.py", str(output_dir / "results"), "--route", route],
        ["getLatency.py", str(test), "--output-dir", str(output_dir / "latency")],
    ]
    for script, *args in stages:
        subprocess.run([sys.executable, str(source / script), *args], check=True)
    print(f"Demo artifacts written to {output_dir}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--route", choices=ROUTES, default="66")
    args = parser.parse_args()
    output_dir = args.output_dir or PROJECT / "data" / f"cpu_demo_{args.route}"
    run_demo(output_dir, args.route)
