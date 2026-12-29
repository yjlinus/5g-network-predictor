# 5G Network Mode Predictor

Offline prediction of reported network-mode changes five seconds ahead using mobile network measurements. Logistic regression and deterministic baselines are compared on chronologically separated driving recordings.

![Held-out warning comparison](results/comparison.png)

## Experiment

- **Data:** 16 download-driving recordings from the University College Cork 5G dataset (2019–2020).
- **Preprocessing:** 3,145 duplicate timestamps removed; 24 seconds contained conflicting mode observations. Labels require an exact five-second match within each recording.
- **Features:** RSRP, RSRQ, movement speed and measured downlink bitrate at the current timestamp.
- **Model:** Median imputation, standardization and balanced-class logistic regression.
- **Validation:** Cutoff selection under a false-alert budget derived from the reference signal rule.
- **Evaluation:** Separate later drives, with correct warnings, false warnings, missed positives, precision and recall.

### Data split

| Subset | Source drives | Drives with eligible points | Prediction points | Positive points |
|---|---:|---:|---:|---:|
| Training | 9 | 8 | 6,973 | 267 |
| Validation | 2 | 2 | 2,127 | 55 |
| Test | 5 | 5 | 1,408 | 54 |
| Total | 16 | 15 | 10,508 | 376 |

## Results

| Method | Correct warnings | False warnings | Missed positives | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| No alerts | 0 | 0 | 54 | Undefined | 0% |
| RSRP ≤ −95 dBm | 30 | 287 | 24 | 9.46% | 55.56% |
| Logistic regression at 0.625 | 34 | 311 | 20 | 9.86% | 62.96% |
| Joint signal rule | 17 | 144 | 37 | 10.56% | 31.48% |
| Logistic regression at 0.650 | 31 | 267 | 23 | 10.40% | 57.41% |

**Raising the cutoff avoided 44 false warnings (14.1%) at the cost of three correct warnings.** Only 31 of 298 warnings were correct at the stricter cutoff. This limits practical use. A silent system achieves 96.16% accuracy while missing all 54 positives, which illustrates why accuracy alone is misleading.

### Choosing settings on the validation drives

The signal rule generated 304 false warnings. Under that limit, the original model cutoff of 0.625 caught 28 positive points and produced 295 false warnings. The two extensions use the same validation drives.

- **Joint signal rule.** Among 63 combinations, the selected pair was RSRP ≤ −80 dBm and RSRQ ≤ −16 dB. Both measurements must be present. The rule caught 29 positive points with 292 false warnings on validation. Its recall fell to 31.48% on the test drives.
- **Stricter cutoff.** The experiment assumed that retaining at least 90% of the original validation hits was acceptable. This required at least 26 hits. Minimizing false warnings under that constraint selected 0.650, with 27 hits and 250 false warnings. Both cutoffs use the same trained model.

The original test results were known before these extensions were designed. This comparison is exploratory. Independent recordings are needed to confirm the trade-off.

## Artifacts

| File | Purpose |
|---|---|
| [5G_Network_Predictor.ipynb](5G_Network_Predictor.ipynb) | Complete experiment and example inference |
| [network_prediction.py](network_prediction.py) | Data processing, splitting, classification and metrics |
| [reporting.py](reporting.py) | Automated plots and dashboard |
| [dashboard.html](results/dashboard.html) | Offline test comparison and validation threshold explorer |
| [test_metrics.csv](results/test_metrics.csv) | Held-out model comparison |
| [validation_metrics.csv](results/validation_metrics.csv) | Validation comparison |
| [joint_grid.csv](results/joint_grid.csv) | All 63 signal cutoff combinations |
| [per_drive.csv](results/per_drive.csv) | Per-recording evaluation |
| [drive_replay.png](results/drive_replay.png) | Recorded journey score visualization |
| [TESTING.md](TESTING.md) | Verification results |

## Reproduce

Python 3.12 or newer is recommended. Install the project dependencies and obtain the original [5G-production-dataset.zip](https://github.com/uccmisl/5Gdataset/blob/master/5G-production-dataset.zip) from the dataset repository. The archive remains separate from this project; the loader checks its SHA-256 checksum. The loader accepts the archive beside the notebook, in Downloads, or in Colab's /content directory.

```bash
python -m pip install -r requirements.txt
python -m jupyterlab 5G_Network_Predictor.ipynb
```

Executing all code cells trains and evaluates the model and generates the results under `results/`. The local dashboard requires no external service.

## Automated verification

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
python verify_experiment.py
```

The pytest suite uses synthetic inputs and needs no source archive. The real-data regression check requires the original measurement archive. The included GitHub Actions workflow runs synthetic-data checks on Python 3.12 and 3.14 when installed at the root of a standalone repository. For a multi-project repository, its paths and working directory must match the project subdirectory.

## Scope and limitations

- The target is a reported network-mode change at a future timestamp; it does not measure a dropped call, interruption, handover failure or coverage loss.
- The reported measurements may be influenced by device, application and radio configuration; downlink bitrate is not the network's maximum capacity.
- The class-balanced output is a relative warning score, not a calibrated probability. The illustrative signal cutoff is not a universal engineering standard.
- Adjacent prediction points can correspond to the same transition. Counts refer to prediction points, not independent transition events.
- The historical measurement archive was used in exploratory aggregate analysis. Later drives were isolated during fitting and threshold selection, but a fully blind evaluation requires an independent recording set.
- This is an offline research case study without a live network integration, automated handover or Ericsson data.

## Source

D. Raca, D. Leahy, C. J. Sreenan and J. J. Quinlan. *Beyond Throughput, The Next Generation: A 5G Dataset with Channel and Context Metrics*. ACM MMSys 2020. [Paper at University College Cork](https://cora.ucc.ie/items/4574b0c6-f441-4323-a0dd-5deda43453ec) · [Data repository](https://github.com/uccmisl/5Gdataset).

An exploratory rule-based baseline preceded the trained classification pipeline and validation-based cutoff comparison.
