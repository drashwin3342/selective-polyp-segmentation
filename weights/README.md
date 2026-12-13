# Checkpoint index

The first eight PyTorch state dictionaries below were used in the main study; the revision checkpoints follow. See the [hash manifest](../checksums.csv) before loading. The checkpoints contain learned parameters and model buffers. Optimizer state is excluded.

| Model key | Architecture | Seed and checkpoint |
|---|---|---|
| `v3` | Primary MobileNetV2 encoder and decoder, 1,528,330 parameters including auxiliary heads | [7](v3_seed7/complete.pt), [17](v3_seed17/complete.pt), [27](v3_seed27/complete.pt) |
| `lraspp` | MobileNetV3-Large LR-ASPP, 3,218,138 parameters | [7](lraspp_seed7/control.pt), [17](lraspp_seed17/control.pt), [27](lraspp_seed27/control.pt) |
| `v2` | Earlier compact student, 353,311 parameters | [7](v2_seed7/complete.pt) |
| `v2kd` | Same student trained with additional DINOv2 supervision | [7](v2kd_seed7/complete.pt) |

For the two primary architectures use [predict_gated.py](../src/predict_gated.py) and the [calibrated thresholds](../results/transfer/thresholds.csv) together. Do not interchange seeds, architectures or operating thresholds. The `policy.json` files are used for historical metadata and checkpoint verification. The two students are evaluated through [transfer_extra.py](../src/transfer_extra.py). The teacher is unnecessary at inference. No training data or third-party initialization files are included.


## Revision checkpoints

| Model key | Architecture | Seed and checkpoint | Training record |
|---|---|---|---|
| `mixedres` | Released MobileNetV2 model retrained with each batch at 160 or 256 pixels | [7](mixedres_seed7/complete.pt), [17](mixedres_seed17/complete.pt) | [results/upgrade/training](../results/upgrade/training/) |
| `ctrl160` | Same code, 160 pixels only (control) | [7](ctrl160_seed7/complete.pt) | same |
| `pvtb0` | PVTv2-b0 encoder with a 64-channel FPN decoder, 3,738,657 parameters | [7](pvtv2_b0_seed7/model.pt), [17](pvtv2_b0_seed17/model.pt), [27](pvtv2_b0_seed27/model.pt) | [results/pvtv2/training](../results/pvtv2/training/) |
| `pvtb2` | PVTv2-b2 encoder with the same decoder, 25,211,521 parameters | Release assets: [7](https://github.com/drashwin3342/selective-polyp-segmentation/releases/download/v2.0-revision/pvtv2_b2_seed7.pt), [17](https://github.com/drashwin3342/selective-polyp-segmentation/releases/download/v2.0-revision/pvtv2_b2_seed17.pt), [27](https://github.com/drashwin3342/selective-polyp-segmentation/releases/download/v2.0-revision/pvtv2_b2_seed27.pt) | same |

Load the MobileNetV2 revision checkpoints with `upgrade/score_release_format.py` and the PVTv2 checkpoints with `upgrade/models.py` (`build('pvtv2_b0_fpn' or 'pvtv2_b2_fpn', pretrained=False)`, then `load_state_dict`); `upgrade/scores.py --ckpt` does both. Inputs are RGB scaled to [−1, 1]; the PVTv2 state dictionaries hold the ImageNet normalisation as buffers. The PVTv2-b2 files are 96 MB each, so they are attached to the [v2.0-revision release](https://github.com/drashwin3342/selective-polyp-segmentation/releases/tag/v2.0-revision) instead of the repository. Their SHA-256 values:

~~~text
73b91203da481e0f975d1088bf9032cd6a00485d766737720df7a3b892776224  pvtv2_b2_seed7.pt
2fb5503ed2d418bb1bc81810ef48ca6b0063a4d63b829367d595f0787eb1d5a6  pvtv2_b2_seed17.pt
60358a0623379924ef15ec0f123fb6e2f630a6bee76012eeab51c1c6ddb3f9d2  pvtv2_b2_seed27.pt
~~~

The other files are covered by [checksums.csv](../checksums.csv).
