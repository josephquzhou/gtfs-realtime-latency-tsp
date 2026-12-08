"""Plot the signed position errors from the combined evaluation."""

from argparse import ArgumentParser
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def plot_results(results_dir, route):
    models = {"svr": "SVR", "mlp": "MLP", "mean": "Hourly mean"}
    results = {
        label: pd.read_csv(results_dir / f"data_result_{key}.csv")
        for key, label in models.items()
    }
    figure, axis = plt.subplots(layout="constrained")
    for label, data in results.items():
        axis.ecdf(data["diff"], label=label)
    axis.set(xlabel="Signed position error (m)", ylabel="Cumulative probability", title=f"MBTA route {route}")
    axis.legend()
    figure.savefig(results_dir / "position_error_cdf.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(layout="constrained")
    axis.hist(
        [data["diff"] for data in results.values()], bins=45, density=True,
        histtype="step", label=list(results),
    )
    axis.set(xlabel="Signed position error (m)", ylabel="Probability density", title=f"MBTA route {route}")
    axis.legend()
    figure.savefig(results_dir / "position_error_density.png", dpi=150)
    plt.close(figure)

    figure, axis = plt.subplots(layout="constrained")
    for label in ("MLP", "SVR"):
        data = results[label]
        axis.scatter(data["time_increase"], data["diff"], s=4, alpha=0.5, label=label)
    axis.set(
        xlabel="Simulated latency (s)", ylabel="Signed position error (m)", title=f"MBTA route {route}",
    )
    axis.legend()
    figure.savefig(results_dir / "position_error_vs_latency.png", dpi=150)
    plt.close(figure)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("results_dir", type=Path)
    parser.add_argument("--route", choices=("66", "215"), default="66")
    args = parser.parse_args()
    plot_results(args.results_dir, args.route)
