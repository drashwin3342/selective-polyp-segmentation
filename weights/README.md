# Checkpoint index

These eight PyTorch state dictionaries were used in the revised evaluation. See the [hash manifest](../checksums.csv) before loading. The checkpoints contain learned parameters and model buffers. Optimizer state is excluded.

| Model key | Architecture | Seed and checkpoint |
|---|---|---|
| `v3` | Primary MobileNetV2 encoder and decoder, 1,528,330 parameters including auxiliary heads | [7](v3_seed7/complete.pt), [17](v3_seed17/complete.pt), [27](v3_seed27/complete.pt) |
| `lraspp` | MobileNetV3-Large LR-ASPP, 3,218,138 parameters | [7](lraspp_seed7/control.pt), [17](lraspp_seed17/control.pt), [27](lraspp_seed27/control.pt) |
| `v2` | Earlier compact student, 353,311 parameters | [7](v2_seed7/complete.pt) |
| `v2kd` | Same student trained with additional DINOv2 supervision | [7](v2kd_seed7/complete.pt) |

For the two primary architectures use [predict_gated.py](../src/predict_gated.py) and the [calibrated thresholds](../results/transfer/thresholds.csv) together. Do not interchange seeds, architectures or operating thresholds. The `policy.json` files are used for historical metadata and checkpoint verification. The two students are evaluated through [transfer_extra.py](../src/transfer_extra.py). The teacher is unnecessary at inference. No training data or third-party initialization files are included.
