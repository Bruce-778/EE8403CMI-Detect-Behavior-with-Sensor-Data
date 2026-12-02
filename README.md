# CMI wrist gesture recognition

We use wrist sensor recordings to classify eight target gestures and ten everyday movements.

## Method

**Initial CNN.** We started with a masked residual 1D CNN that predicts one of 18 gestures from the wrist’s inertial measurement unit (IMU). When thermopile or time-of-flight (ToF) readings are available, a multisensor CNN combines them with the IMU data.

**Our method (final).** To handle missing readings, we select one of four branches according to whether ToF and wrist rotation data are available. The model weights frames by their predicted movement phase and predicts the gesture jointly with posture and initial movement. The CMI score groups all ten everyday movements together, so we train the two IMU-only branches to recognize the nine scoring groups and to distinguish targets from everyday movements.

## Five-fold validation

Our final model scored higher than the initial CNN in all three conditions. The largest gain was with IMU alone, from 0.7872 to 0.8324. The table reports mean CMI scores ± sample standard deviations across five participant-disjoint folds (8,151 recordings from 81 participants).

| Sensor input | Initial CNN baseline | Our method without grouped IMU losses | Our method (final) |
| --- | ---: | ---: | ---: |
| Sensors as recorded | 0.852029 ± 0.008719 | 0.891362 ± 0.012919 | **0.891716 ± 0.012698** |
| Auxiliary sensors masked for about half the sequences | 0.821455 ± 0.011675 | 0.861310 ± 0.013242 | **0.861624 ± 0.011197** |
| IMU only | 0.787194 ± 0.014102 | 0.831799 ± 0.013723 | **0.832369 ± 0.012404** |

[Dataset](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data/data)
