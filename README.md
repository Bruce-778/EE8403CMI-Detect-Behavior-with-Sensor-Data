# CMI Wrist Gesture Recognition (`cnn_dynamics_mixup` & Hybrid IMU Metric-Loss)

This EE8403 course project studies how well a wrist-worn device can distinguish eight target gestures from everyday movements when auxiliary proximity (THM/ToF) measurements are missing, using the [Child Mind Institute sensor benchmark](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data).

The repository retains both:
1. **Our physics-dynamics grouped CNN (`cnn_dynamics_mixup`)** — IMU-only Model A and multi-sensor (IMU + THM + ToF) Model B across 5 subject-disjoint folds, with recorded Kaggle **Public 0.839556 / Private 0.833362** and fixed 5-fold development CV **0.852029 ± 0.008719**.
2. **Our IMU auxiliary metric-loss optimization (`second_place_base_imu_metric_loss`)** — adding official 9-class grouped soft cross-entropy (`0.5×`) and binary target-status BCE (`0.1×`) to the IMU branches, evaluated across all 8,151 sequences.

## Five-fold validation results

All models reuse the same five participant-disjoint folds in [configs/folds.csv](configs/folds.csv) (`StratifiedGroupKFold`, grouped by `subject`, stratified by `gesture`). The official CMI score gives equal weight to binary target-detection F1 and macro F1 over nine groups (eight target gestures plus `non_target`).

| Input condition | `cnn_dynamics_mixup` (Public 0.839556 / Private 0.833362) | Hybrid IMU metric-loss (`second_place_base_imu_metric_loss`) |
| --- | ---: | ---: |
| Sensors as recorded | **0.852029 ± 0.008719** | **0.891716 ± 0.012698** |
| Auxiliary sensors masked (~50% fixed subset) | 0.821455 ± 0.011675 | 0.861624 ± 0.011197 |
| IMU only | 0.787194 ± 0.014102 | 0.832369 ± 0.012404 |

Values are five-fold means ± sample standard deviation (`ddof=1`).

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
