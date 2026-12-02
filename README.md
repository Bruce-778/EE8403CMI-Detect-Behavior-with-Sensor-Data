# CMI wrist gesture recognition

We classify eight target gestures and ten everyday movements using wrist sensor data. The CMI score averages target-detection F1 and macro F1 across nine gesture groups. To train for both, we added a loss for each task to the inertial measurement unit (IMU) branches.

## Five-fold validation

Our final model scored higher than both baselines under all three sensor conditions. Scores are means ± sample standard deviations across the same five participant-disjoint folds (8,151 sequences from 81 participants).

| Sensor input | Earlier CNN baseline | Baseline without auxiliary IMU losses | Our method (final) |
| --- | ---: | ---: | ---: |
| Sensors as recorded | 0.852029 ± 0.008719 | 0.891362 ± 0.012919 | **0.891716 ± 0.012698** |
| Auxiliary sensors masked for about half the sequences | 0.821455 ± 0.011675 | 0.861310 ± 0.013242 | **0.861624 ± 0.011197** |
| IMU only | 0.787194 ± 0.014102 | 0.831799 ± 0.013723 | **0.832369 ± 0.012404** |

[Dataset](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data) · [Fold results](experiments/results/second_place_hybrid_imu_group_loss_v1.json) · [Model code credits](src/cmi_project/vendor/second_place/UPSTREAM.md)
