# Model code credits

The sensor models, feature functions and phase-wise Mixup implementation come from [Yamato Arai’s CMI repository at commit `cb53f8d`](https://github.com/Yamato-Arai/kaggle-cmi-detect-behavior-2nd-place-solution/tree/cb53f8d0cc82f33b86403ba35c5a580930475528). The seven files from that snapshot are listed with their SHA-256 hashes in the [source manifest](../../../../configs/second_place_source.json).

For our five-fold experiment, we designed the IMU training objective around the two components of the CMI score. The [loss implementation](../../second_place_hybrid.py) groups the joint predictions by gesture group and by target status.
