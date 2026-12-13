# Selective polyp segmentation at two resolutions

Research code and trained checkpoints for **When Should a Polyp Segmenter Revisit an Image at Higher Resolution?** by Ashwini Kumar Upadhyay. This repository accompanies a research manuscript under development. No journal acceptance or clinical validation is claimed.

A shared segmenter processes a 160 × 160 view first. It returns an empty mask for weak foreground evidence, accepts a confident first mask, and processes a 256 × 256 view only in between. Both inputs are resized directly from the source. The score is the mean of the largest 256 logits on a 160 × 160 grid. The rejection floor is −2. Each checkpoint has its own upper threshold calibrated on 50 Kvasir V2 normal-cecum frames.

![Decision rule for a low-resolution pass, an early stop and a conditional second pass](figures/decision.png)

## Start here

| Goal | What to run or open |
|---|---|
| Verify the release without third-party packages | `python reproduce.py verify` |
| Rebuild the key results without images or a GPU | `python reproduce.py summary --run audit` |
| Predict one image with the included weights | `python src/predict_gated.py path/to/image.png --output runs/example --cpu` |
| Download data, evaluate or retrain | [Reproduction guide](docs/REPRODUCE.md) and [dataset sources](DATASETS.md) |
| Inspect saved results | [Main table](results/transfer/summary.csv), [paired intervals](results/transfer/intervals.csv), [matched budget](results/transfer/budget_intervals.csv) |
| Map results to files and models | [Experiment map](docs/RESULTS.md) and [weights](weights/README.md) |
| Rerun the revision analyses or the PVTv2 experiments | [Revision experiments](upgrade/README.md) |

## Install

Use Python 3.9–3.11 with a compatible PyTorch and torchvision pair. The original environment used Python 3.9.13, torch 1.12.1+cu116 and torchvision 0.13.1+cu116. The guide includes the historical package versions. The PVTv2 experiments also used timm 0.9.16. The following example uses a separate environment on Windows PowerShell.

~~~powershell
git clone https://github.com/drashwin3342/selective-polyp-segmentation.git
Set-Location selective-polyp-segmentation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python reproduce.py verify
python -m unittest discover -s tests -v
python reproduce.py summary --run audit
~~~

On Linux or macOS, use `cd selective-polyp-segmentation` and `source .venv/bin/activate`. For GPU use, install compatible torch and torchvision builds first. The summary command writes fresh tables to `runs/audit/results/transfer/` and figures to `runs/audit/generated/`. Use a new run name on repetition. The reference files remain intact.

## What the experiments showed

PolypGen results are means over three separately trained MobileNetV2 models. The analysis includes 627 positive frames and 855 negative frames. We report another 126 frames separately because their positive identifiers conflict with empty masks.

| Policy | Positive Dice | Negative frames with a mask | Second pass | Mean convolution cost, millions of MACs | Median latency, ms |
|---|---:|---:|---:|---:|---:|
| Calibrated 160 only | 0.49333 | 3.74% | 0% | 262.8 | 10.55 |
| Calibrated 256 only | 0.55202 | 5.58% | 0% | 672.8 | 10.84 |
| Full cascade | 0.52095 | 4.13% | 73.10% | 754.6 | 22.98 |
| Gated cascade | 0.52005 | 3.90% | 35.63% | 502.5 | 15.64 |

The gate retained 111 of 113 overlapping recoveries and reduced convolution multiply–accumulates by 33.4% relative to the full cascade. At the same number of second passes, it gained 0.01797 Dice over random selection while raising the alarm rate by 0.29 percentage points. The calibrated 256-only model was faster on the tested GPU and had higher positive-frame Dice. Timings used seed 7 and 256 frames on an RTX 3050 Laptop GPU with inputs already on the device.

## Revision: calibration, stronger training and stronger backbones

The revision tested whether the cascade's advantage survives fair comparisons. Code is in [upgrade/](upgrade/), results in [results/upgrade/](results/upgrade/) and [results/pvtv2/](results/pvtv2/). The short answer is no: with the released models it is at best non-inferior, and with mixed-resolution training or PVTv2 encoders a single pass at the right resolution is as accurate and cheaper.

**Matched alarm rate (released MobileNetV2 models, PolypGen).** Each policy's threshold is chosen to give at most 5% negative frames with a mask, and a group bootstrap over the 29 PolypGen sequences or centres re-selects thresholds in every replicate. The gated cascade (rejection floor *g* = 0) reached Dice 0.566 at 420 million multiply–accumulates (MMAC) per frame, against 0.542 at 673 MMAC for the 256-pixel pass. The 95% interval of the difference, −0.006 to 0.049, includes zero ([matched_alarm.csv](results/upgrade/matched_alarm.csv), [matched_alarm_ci.csv](results/upgrade/matched_alarm_ci.csv)).

**Calibration on held-out groups.** Learn-then-Test calibration controls the alarm rate and the rate of missed recoveries on calibration groups. On held-out groups the LTT-selected gate was within 0.004 Dice of the best single pass, and 23–31% of held-out folds exceeded the nominal alarm level ([ltt_summary.csv](results/upgrade/ltt_summary.csv)). Re-drawing the 50 calibration frames moved seed-17 Dice between 0.34 and 0.60 (5th to 95th percentile of 1,000 draws; [calibration_noise.csv](results/upgrade/calibration_noise.csv)).

**Mixed-resolution retraining.** Training each batch at 160 or 256 pixels lowered the 160-pixel detection AUROC (about 0.90 to 0.85) and removed the advantage: at 5% alarms the 256-pixel pass reached 0.553 Dice against 0.536–0.542 for the gated cascades (seeds 7 and 17). A 160-only control trained with the same code reproduced the original pattern ([mixedres_matched_alarm.csv](results/upgrade/mixedres_matched_alarm.csv)).

**PVTv2 encoders on the standard benchmark.** PVTv2-b0 and PVTv2-b2 encoders with an FPN decoder were trained on the 1,450-image Kvasir-SEG + CVC-ClinicDB split ([datasets](DATASETS.md#standard-benchmark-used-for-the-pvtv2-experiments)), three seeds each, and evaluated on the five standard test sets and on PolypGen.

| Model, policy | Kvasir | ClinicDB | ColonDB | ETIS | CVC-300 | PolypGen, Dice at 5% alarms | GMAC per frame |
|---|---:|---:|---:|---:|---:|---:|---:|
| PVTv2-b2, 224 px | 0.920 | 0.917 | 0.798 | 0.722 | 0.879 | **0.564** | 1.17 |
| PVTv2-b2, 352 px | 0.913 | 0.931 | 0.786 | 0.762 | 0.873 | 0.538 | 2.89 |
| PVTv2-b2, gated cascade | – | – | – | – | – | 0.559 | 3.29 |
| PVTv2-b0, 224 px | 0.914 | 0.916 | 0.769 | 0.716 | 0.864 | 0.532 | 0.74 |
| PVTv2-b0, 352 px | 0.913 | 0.925 | 0.752 | 0.766 | 0.866 | **0.551** | 1.83 |
| PVTv2-b0, gated cascade | – | – | – | – | – | 0.541 | 1.86 |
| Polyp-PVT (published, 352 px) | 0.917 | 0.937 | 0.808 | 0.787 | 0.900 | – | – |

Positive test sets: mean Dice of each uncalibrated single pass at native resolution, averaged over seeds 7, 17 and 27. The gated cascade needs negative frames for calibration and is evaluated on PolypGen only (Protocol B, 224-pixel grid, *g* = 0). GMAC: billions of multiply–accumulates per frame at the 5% operating point. Rebuild the table with `python -m unittest tests.test_upgrade -v`; the source values are in [table7.json](results/pvtv2/table7.json).

On PolypGen no cascade was the best policy. For PVTv2-b2 the cascade retried about three-quarters of frames and cost more than the 352-pixel pass. Under cross-group Learn-then-Test calibration at a 10% alarm level, the calibrated gate reached 0.602 (b2) and 0.599 (b0) Dice, below the best single pass of each model (0.614 and 0.621), and depending on the policy 20–39% of held-out folds exceeded the alarm level ([pvtb2](results/pvtv2/summary/pvtb2/ltt_summary.csv), [pvtb0](results/pvtv2/summary/pvtb0/ltt_summary.csv)). The two resolutions still favour different images (the 352-pixel pass gained 0.04–0.05 Dice on ETIS, whose polyps are small), so the practical question is which single resolution to deploy, and the matched-alarm protocol answers it.

## Contents and scope

- [src/](src/) contains models, preparation, training, evaluation, inference and plotting code.
- [weights/](weights/) contains the eight checkpoints of the original study and six from the revision (mixed-resolution MobileNetV2 and PVTv2-b0). The three PVTv2-b2 checkpoints (96 MB each) are attached to the [v2.0-revision release](https://github.com/drashwin3342/selective-polyp-segmentation/releases/tag/v2.0-revision). Load only trusted files.
- [results/transfer/](results/transfer/) contains the main study's measurements, [results/upgrade/](results/upgrade/) and [results/pvtv2/](results/pvtv2/) the revision's. Other result folders record earlier development experiments.
- [upgrade/](upgrade/) contains the revision code: calibration and matched-alarm analysis, latency, mixed-resolution and PVTv2 training and scoring.
- [tests/](tests/) contains 22 checks; three rebuild the PVTv2 table from the released per-frame scores and need `pandas`. [checksums.csv](checksums.csv) records SHA-256 hashes of the distributed research files.
- [figures/](figures/) contains the decision diagram and aggregate plots. Source images, example images, the manuscript, private files and downloaded training initializations are excluded.

The analysis is retrospective. Sequence and center identifiers are imperfect proxies for independent patients. Frame-level alarms do not establish clinical safety or alarms per procedure. Do not use this code for patient care.

## Attribution

Please cite the original datasets and model papers linked in [DATASETS.md](DATASETS.md) and identify the repository commit used. OpenAI Codex and Anthropic Claude assisted with implementation, experiment execution, analysis and documentation; the author verified the analyses. The author has not selected an open-source license for the code or weights. Dataset and pretrained-model terms apply independently.
