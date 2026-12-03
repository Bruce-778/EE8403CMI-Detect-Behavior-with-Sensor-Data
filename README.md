# CMI wrist gesture recognition

We use wrist sensor recordings from the [Child Mind Institute benchmark](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data) to classify eight target gestures and ten everyday movements.

## Method

### Initial CNN baseline

- A **masked residual 1D CNN** predicts gestures from inertial measurement unit (IMU) data alone.
- A **multisensor CNN** adds thermopile or time-of-flight (ToF) readings when either is available.

### Our method (final)

- We select one of **four sensor branches** based on whether ToF and wrist rotation readings are available.
- We pool frames by **predicted movement phase**, then jointly predict gesture, posture and initial movement.
- Both IMU-only branches use **grouped losses** to detect targets and classify the nine scoring groups (eight target gestures and one group for everyday movements).

## Five-fold validation

Our final model outperformed the initial CNN in all three sensor conditions. The largest gain was on IMU-only recordings (**0.7872 → 0.8324**).

| Model | Sensors as recorded | Half masked | IMU only |
| :--- | ---: | ---: | ---: |
| Initial CNN baseline | 0.852029 ± 0.008719 | 0.821455 ± 0.011675 | 0.787194 ± 0.014102 |
| Final (no grouped IMU losses) | 0.891362 ± 0.012919 | 0.861310 ± 0.013242 | 0.831799 ± 0.013723 |
| **Our method (final)** | **0.891716 ± 0.012698** | **0.861624 ± 0.011197** | **0.832369 ± 0.012404** |

Scores are means ± sample standard deviations across five participant-disjoint folds (8,151 recordings from 81 participants). For *Half masked*, we removed auxiliary readings from about half the recordings.

The initial CNN (`cnn_dynamics_mixup`) scored **Public 0.839556 / Private 0.833362** on the Kaggle leaderboard. The final method has development-fold results only. The scoring metric gives equal weight to binary target-detection F1 and macro F1 over the nine groups; the folds are in [configs/folds.csv](configs/folds.csv).

[Dataset](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data/data)

## Repository structure

| Path | Purpose |
| --- | --- |
| [configs/cnn_dynamics_mixup.json](configs/cnn_dynamics_mixup.json) | Model and training configuration for `cnn_dynamics_mixup` |
| [configs/preprocessing_dynamics.json](configs/preprocessing_dynamics.json) | Fold-fitted physical/dynamics preprocessing settings |
| [configs/posttraining.json](configs/posttraining.json), [configs/representation.json](configs/representation.json) | Post-training distillation/finetuning and representation study settings |
| [configs/main_experiment.json](configs/main_experiment.json) | Settings and audit provenance for `second_place_base_imu_metric_loss` |
| [src/cmi_project/](src/cmi_project/) | CNN models (`cnn.py`, `cnn_data.py`, `cnn_training.py`, `inference.py`, `preprocessing.py`), hybrid modules (`second_place*.py`, `masked_batchnorm.py`), validation, and evaluation |
| [scripts/](scripts/) | Dataset analysis, fold verification, CNN training/export/submission check, and hybrid training/evaluation |
| [tests/](tests/) | Unit tests covering preprocessing, CNN inputs/models, inference, validation, artifact boundaries, and hybrid losses |
| [experiments/results/](experiments/results/) | Compact JSON summaries for CNN and hybrid experiments |
| [report/](report/) | Reproducible scripts and expected tables for report Tables 6 and 10 |

## Environment and usage

Use the [`cmi` Conda environment](environment.yml) (`D:\anaconda\envs\cmi\python.exe` with `-s` on Windows) and place raw competition CSV files under `data/`.

```powershell
# Run the full test suite.
python -s -m unittest discover -s tests -v

# CNN pipeline: train A/B across 5 folds, summarize, evaluate scenarios, and check submission bundle.
python -s -u scripts/run_winner_experiments.py --data-dir data --device cuda
python -s scripts/export_kaggle_submission.py
python -s scripts/check_kaggle_submission.py

# Hybrid optimization: display verified results or verify local artifact/OOF hashes.
python -s scripts/main_experiment.py status
python -s scripts/main_experiment.py status --verify
python -s -u scripts/main_experiment.py train --device cuda --output outputs/second_place/hybrid_imu_next
```

## Documentation

- [CNN & main experiment notes](experiments/README.md) and [Kaggle CNN scoring](experiments/WINNER_RESULTS.md)
- [Post-training study](experiments/POSTTRAINING.md) and [Representation learning study](experiments/REPRESENTATION.md)
- [Hybrid IMU metric-loss log](experiments/SECOND_PLACE_HYBRID.md) and [Main result record](experiments/results/second_place_hybrid_imu_group_loss_v1.json)
