# Code history and validation

## Source code

The original research code was maintained in a private repository. The revision below identifies the source used for this standalone version.

The location and dwell estimators, combined evaluation, and feed-latency analysis come from the February 14, 2024 revision `e0f3ce7` on the `gtfs_learn_route66` branch. The Route 215 study geometry comes from `helper_2150160.py` in that revision.

The standalone project retains the archived model inputs, hourly-mean baselines, and full SVR and MLP parameter grids. It runs on CPU with scikit-learn 1.2.2, the version reported in the paper.

## Changes for standalone use

- The commands accept a route and explicit input and output paths. Training and evaluation share a log reader, and feature construction stays within each trip.
- The combined predictor updates the stop and road segment when a bus enters a stop. It avoids applying dwell again at the same stop after departure.
- The hourly dwell baseline defaults to zero for hour-and-stop combinations with no training observations.
- Feed-latency analysis counts messages from different vehicles or trips that share a timestamp.

Original logs, model checkpoints, and generated outputs stay in local data directories. Release licensing and permission to distribute the source still need confirmation before publication.

## What the CPU demos verified

Both routes ran end to end from a clean standalone checkout using generated logs and one candidate per estimator.

| Route | Held-out observations evaluated |
| --- | ---: |
| 66 | 65 |
| 215 | 179 |

Each run produced six model files, per-model predictions, a comparison CSV, three position-error plots, and a feed-latency report. The demo uses a looser MLP convergence tolerance to keep the fits short. Reproduction of the published results with the original field data remains unverified.
