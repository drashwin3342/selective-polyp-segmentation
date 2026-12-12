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

## Install

Use Python 3.9–3.11 with a compatible PyTorch and torchvision pair. The original environment used Python 3.9.13, torch 1.12.1+cu116 and torchvision 0.13.1+cu116. The guide includes the historical package versions. The following example uses a separate environment on Windows PowerShell.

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

## Contents and scope

- [src/](src/) contains models, preparation, training, evaluation, inference and plotting code.
- [weights/](weights/) contains eight final checkpoints. Load only trusted files.
- [results/transfer/](results/transfer/) contains revised-study measurements. Other result folders record earlier development experiments.
- [tests/](tests/) contains 19 checks. [checksums.csv](checksums.csv) records SHA-256 hashes of the distributed research files.
- [figures/](figures/) contains the decision diagram and aggregate plots. Source images, example images, the manuscript, private files and downloaded training initializations are excluded.

The analysis is retrospective. Sequence and center identifiers are imperfect proxies for independent patients. Frame-level alarms do not establish clinical safety or alarms per procedure. Do not use this code for patient care.

## Attribution

Please cite the original datasets and model papers linked in [DATASETS.md](DATASETS.md) and identify the repository commit used. OpenAI Codex assisted with implementation, experiment execution, analysis and documentation. The author has not selected an open-source license for the code or weights. Dataset and pretrained-model terms apply independently.
