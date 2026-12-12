# Datasets and model sources

All image files and pretrained initializations are obtained from their providers. Before downloading, check the applicable terms and attribution requirements. Keep files under the selected run’s `data/` directory. The release contains per-frame identifiers and measurements, with no image or mask archive.

## Revised study

| Resource | How to obtain the exact input | Role |
|---|---|---|
| [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/) · [ZIP](https://datasets.simula.no/downloads/kvasir-seg.zip) · [paper](https://doi.org/10.1007/978-3-030-37734-2_37) | Save the unmodified ZIP as `kvasir-seg.zip` without extracting it. The prepare command verifies its digest. | 1,000 images. The locked [manifest](results/split.csv) assigns 584 to training, 134 to an earlier decision head, 91 to earlier calibration, 90 to development evaluation and 101 to exclusions. All 1,000 are used for overlap screening. |
| [Kvasir V2](https://datasets.simula.no/kvasir/) · [pinned cecum mirror](https://huggingface.co/datasets/San-D/Kvasir_V2/tree/7121044/kvasir-dataset-v2/normal-cecum) · [paper](https://doi.org/10.1145/3083187.3083212) | Automatic download by `normal_controls.py` using San-D revision `7121044`. The public preparation script uses the [fixed split](results/normal_split.csv) and verifies every hash. | 50 calibration images and 50 development controls. Normal-cecum labels are proxy negatives. |
| [PolypGen](https://github.com/DebeshJha/PolypGen) · [processed mirror](https://huggingface.co/datasets/EmpyreanCz/PolypGen2021-processed/tree/50abe2e422) · [paper](https://doi.org/10.1038/s41597-023-01981-y) | Automatic bounded range requests from the processed tar archive at revision `50abe2e422`. The split and green-channel masks come from this derivative. | All 1,608 validation frames were scored. The primary set uses 627 positives and 855 negatives. The 126 positive identifiers with empty masks are analyzed separately. |
| [CVC test archive](https://huggingface.co/datasets/doantrongthai/Polyp_Segmentation/tree/02b7a6af20) | Automatic range requests from `dataset.zip`, revision `02b7a6af20`. Only the CVC test folders are extracted. | [CVC-ClinicDB](https://doi.org/10.1016/j.compmedimag.2015.02.007) has 62 pairs, [CVC-300](https://doi.org/10.1155/2017/4037190) has 60 and [CVC-ColonDB](https://doi.org/10.1016/j.patcog.2012.03.002) has 380. Pairs are matched by filename. |

The PolypGen derivative is attributed to S. Ali et al. and the EmpyreanCz processing release under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The local examples script resizes frames, overlays contours and displays model predictions. Follow upstream terms for any further redistribution. The [identifier audit](results/transfer/mapping.csv) compares the 380 public ColonDB pairs with an earlier archive. The earlier archive is unnecessary for the revised quantitative evaluation. For historical ETIS experiments see the [dataset publication](https://doi.org/10.1007/s11548-013-0926-3) and the test archive above. The historical ETIS JPEGs and mask files may differ in encoding from that mirror.

## Initialization files for retraining only

The model downloads below are unnecessary for single-image predictions, summary replay or evaluation with the bundled checkpoints.

| Initialization | Save under the run's data folder as |
|---|---|
| [MobileNetV2](https://download.pytorch.org/models/mobilenet_v2-7ebf99e0.pth) · [paper](https://arxiv.org/abs/1801.04381) | `mobilenet_v2-7ebf99e0.pth` |
| [MobileNetV3-Large](https://download.pytorch.org/models/mobilenet_v3_large-5c1a4163.pth) · [paper](https://arxiv.org/abs/1905.02244) | `mobilenet_v3_large-5c1a4163.pth` |
| [DINOv2 small](https://huggingface.co/facebook/dinov2-small/resolve/main/model.safetensors) · [paper](https://arxiv.org/abs/2304.07193) | `dinov2-small.safetensors` for the exploratory student. Only the pinned full-precision checkpoint below is supported. |

### Expected SHA-256 values

~~~text
03b30e21d584e04facf49397a2576738fd626815771afbbf788f74a7153478f7  kvasir-seg.zip
7ebf99e03e254b273379b23edca7ec0da9f48273b23a332b93c1c99d49e86e8f  mobilenet_v2-7ebf99e0.pth
5c1a416349c4cf298f2a6a5e2600ed0ee55e604713578f5e74e6bc8bcaef7997  mobilenet_v3_large-5c1a4163.pth
ae1e99fcefd534ed978cdeb8326f08030c96e28b7a81ffcbc98a857c84d14be1  dinov2-small.safetensors
~~~

Use `Get-FileHash -Algorithm SHA256 path/to/file` in PowerShell. If the provider changes an archive, retain the new version separately and investigate the discrepancy before comparing measurements.
