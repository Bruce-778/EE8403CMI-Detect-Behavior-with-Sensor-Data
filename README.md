# CMI wrist gesture recognition

We use wrist sensor recordings to classify eight target gestures and ten everyday movements.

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

[Dataset](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data/data)
