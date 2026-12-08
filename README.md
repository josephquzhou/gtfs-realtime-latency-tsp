# GTFS Realtime Latency Compensation for Transit Signal Priority

Delayed GTFS Realtime messages report where a bus was at the time of its last position measurement. This project estimates how far the bus has traveled since that measurement and how long it may remain at a stop. It compares support vector regression (SVR) and a multilayer perceptron (MLP) with an hourly-mean baseline. It also summarizes feed latency and update intervals from archived logs.

## Citation

Zhou, J. Q., Jackson, J., Stravitz, P., Barlow, G. J., & Koonce, P. (2025). Addressing Data Latency in GTFS (General Transit Feed Specification) Realtime to Improve Transit Signal Priority. *Transportation Research Record, 2679*(1), 1329–1341. [Published article](https://doi.org/10.1177/03611981241255027)

## Install

From the project root, use Python 3.11.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-standalone.txt
```

Training and inference run on a CPU without a GPU or CUDA.

## Run the demo

```bash
python examples/run_cpu_demo.py
python examples/run_cpu_demo.py --route 215
```

Each run generates eight training trips and three held-out trips. It reads the generated logs, trains the location and dwell estimators, evaluates all three model pairs, and writes plots and a latency report. The default route is 66. Outputs go under `data/cpu_demo_66/` or `data/cpu_demo_215/`.

The demo fits one candidate per machine-learning model to limit runtime. Its results describe simulated trips. The full training commands below use the archived five-fold parameter grids.

## Run with archived data

Use separate log directories for training and held-out evaluation. For a field run following the paper, place the first 14 weekdays in the training directory and the final weekday in the evaluation directory. Keep each route's models and results in its own output directory.

```bash
python src/learn_loc_alg.py /path/to/training-logs --route 66 --output-dir data/route_66
python src/learn_dwell_alg.py /path/to/training-logs --route 66 --output-dir data/route_66
python src/modelTest.py /path/to/held-out-logs --route 66 --output-dir data/route_66
python src/plot_results.py data/route_66/results --route 66
python src/getLatency.py /path/to/latency-logs --output-dir data/agency_latency
```

For Route 215, use `--route 215` on the first four commands and substitute `data/route_215` for `data/route_66`. The latency analyzer can process an agency's logs independently of the model experiments. See [analysis inputs and outputs](docs/analysis-inputs-and-outputs.md) for log fields, units, and evaluation metrics.

| Directory | Contents |
| --- | --- |
| `models/` | Location and dwell estimators for SVR, MLP, and hourly mean |
| `results/` | Prepared features, per-observation predictions, comparison CSV, and three PNG plots |
| Latency command output | Hourly summary CSV, observation workbook, and update-interval plot |

The repository includes a synthetic log generator. Recreating the published tables and figures requires the original agency and MBTA research logs.

## Code history and validation

See [code history and validation](docs/code-history-and-validation.md) for the archived code, changes for standalone use, and CPU demo results.
