# Source and release notes

The location, dwell, combined evaluation, and feed-latency code comes from the repository's February 14, 2024 revision `e0f3ce7` on `gtfs_learn_route66`. The Route 215 study geometry comes from `helper_2150160.py` in the same revision. The standalone project preserves the archived estimator features, hourly baseline structure, and full SVR and MLP parameter grids. The analysis requires a CPU and uses scikit-learn 1.2.2, the version reported in the paper.

The export adds route selection and explicit input and output paths. It uses the same log reader for training and evaluation and limits feature construction to rows within each trip. The combined predictor updates stop and segment features when it enters a stop and avoids reapplying dwell at the same stop after departure. The hourly dwell baseline uses zero when the training data has no observations for a given hour and stop. The feed analysis distinguishes vehicles and trips that share a message timestamp. These changes affect edge cases in the archived scripts.

The manifest is relative to the project root. Copy the listed files to the root of a standalone checkout. The manifest includes public workflow code and generated-data tooling. Original logs, model checkpoints, and generated outputs stay in local data directories. Confirm the release license and permission to redistribute source before publishing.

## Validation

Both CPU demos ran from a temporary checkout containing only the files in the export manifest. The Route 66 run evaluated 65 observations and the Route 215 run evaluated 179 observations. Each wrote six model files, per-model predictions, a comparison CSV, three position-error plots, and the feed-latency report. Some Route 66 MLP cross-validation fits reached the archived iteration limit. The smoke tests used generated observations and one candidate per estimator. Field-data reproduction of the published results remains unverified.
