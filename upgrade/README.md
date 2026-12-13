# Revision experiments

Code for the revised study: risk-controlled calibration, matched-alarm comparisons, mixed-resolution retraining and the standard-protocol PVTv2 experiments. It runs alongside the original release in `src/` and does not modify anything in `src/`. Its outputs are in [results/upgrade](../results/upgrade/) and [results/pvtv2](../results/pvtv2/); see [docs/RESULTS.md](../docs/RESULTS.md#revision-experiments) for a file-by-file map.

| Script | What it does | Needs |
|---|---|---|
| `analysis.py` | Matched-alarm operating characteristic with a group bootstrap that re-selects thresholds in every replicate; multi-risk Learn-then-Test (LTT) calibration on held-out PolypGen groups; calibration-noise resampling; detection AUROC. Works on any per-frame CSV in the release schema. | CPU, seconds to minutes |
| `latency.py` | Batch-one latency of the low, high, full-cascade and gated policies on CPU or GPU, replaying the observed retry decisions and including resizing from the source frame. | Released weights |
| `train_multires.py` | Retrains the released MobileNetV2 model with each batch drawn at 160 or 256 pixels (otherwise the original recipe). | Kvasir-SEG ZIP, ImageNet MobileNetV2 checkpoint |
| `score_release_format.py` | Scores any MobileNetV2 (RefinerV3) checkpoint on the released cohorts (cecum, CVC, PolypGen) and writes per-frame CSVs in the `results/transfer` schema. | `.npz` cohorts from `src/external_data.py` |
| `models.py`, `data.py`, `train.py`, `scores.py` | Standard-protocol experiments: MobileNetV2-FPN, LR-ASPP and PVTv2-b0/b2 encoders (timm) with an FPN decoder, mixed-resolution training on the 1,450-image Kvasir-SEG + CVC-ClinicDB split, structure loss, mixed precision. `scores.py` writes the per-frame schema plus native-resolution Dice. | GPU recommended, `timm` |
| `run_all_gpu.py` | One command for the PVTv2 experiments: checks the setup, trains, scores the five test sets and PolypGen, runs `analysis.py` and writes `table7.json`. Resumes after interruption. | GPU, data as below |
| `prepare_pranet_data.py` | Unzips the PraNet `TrainDataset.zip` and `TestDataset.zip` into `data/` and checks the image and mask counts. | The two ZIPs |
| `export_polypgen.py` | Writes the 1,608 PolypGen validation frames as full-resolution PNG image/mask pairs from the tar parts that `src/external_fetch.py` downloads. | `pg_parts` folder |

Install `pandas` and `timm` in addition to the main requirements (`pip install -r requirements.txt` covers both). The PVTv2 models were trained with Python 3.9, torch 1.12.1+cu116 and timm 0.9.16 on an RTX 3050 Laptop GPU (4 GB). The released checkpoints also load with timm 1.0.

## Reproduce the new analyses without a GPU or images

```bash
python upgrade/analysis.py --scores results/transfer --dataset PolypGen --models v3 lraspp \
    --seeds 7 17 27 --out runs/upgrade_analysis
python upgrade/analysis.py --scores results/pvtv2/scores --dataset PolypGen --models pvtb2 \
    --seeds 7 17 27 --out runs/pvtb2_analysis
python -m unittest tests.test_upgrade -v      # rebuilds Table 7 from results/pvtv2/scores
python upgrade/latency.py --release v3 --seed 7 --scores results/transfer/PolypGen_v3_7.csv \
    --threshold 5.362642 --device cpu --threads 2 --out runs/latency_cpu.csv
```

## Mixed-resolution retraining

```bash
python upgrade/train_multires.py --data data/kvasir_train_ms.npz --init data/mobilenet_v2-7ebf99e0.pth \
    --sides 160 256 --seed 7 --out runs/mixedres_seed7
python upgrade/score_release_format.py --ckpt runs/mixedres_seed7/complete.pt --tag ms --seed 7 \
    --data data --out runs/scores_ms
python upgrade/analysis.py --scores runs/scores_ms --dataset PolypGen --models ms --seeds 7 17 --out runs/ms_analysis
```

`kvasir_train_ms.npz` holds the 584 training images of `results/split.csv`, resized from the original ZIP to 160 and 256 pixels (keys `x160, y160, x256, y256, ids`). Use `--sides 160` for the single-resolution control. The released checkpoints are `weights/mixedres_seed7`, `weights/mixedres_seed17` and `weights/ctrl160_seed7`; seed 27 was not trained. These runs used two CPU cores (about 30 minutes per seed).

## Standard protocol with PVTv2 encoders

1. Download `TrainDataset.zip` and `TestDataset.zip` from the links in [DATASETS.md](../DATASETS.md#standard-benchmark-used-for-the-pvtv2-experiments) into the repository folder, then run `python upgrade/prepare_pranet_data.py --train TrainDataset.zip --test TestDataset.zip`. This gives `data/TrainDataset/{images,masks}` (1,450 pairs) and `data/TestDataset/<set>/{images,masks}` for Kvasir (100), CVC-ClinicDB (62), CVC-ColonDB (380), ETIS-LaribPolypDB (196) and CVC-300 (60).
2. Prepare the external cohorts as in the [reproduction guide](../docs/REPRODUCE.md) (`python reproduce.py setup --run external`, then `python reproduce.py prepare --run external`). This downloads the PolypGen tar parts to `runs/external/data/pg_parts`. Then run `python upgrade/export_polypgen.py --parts runs/external/data/pg_parts --out data/PolypGen`.
3. Run everything:

```bash
python upgrade/run_all_gpu.py --models pvtv2_b2_fpn pvtv2_b0_fpn --seeds 7 17 27
```

The defaults are those of the reported runs: sides 224, 288 and 352 during training, 60 epochs, AdamW with learning rate 1e-4 for the encoder and 1e-3 for the decoder and a one-cycle schedule, batch 4 for PVTv2-b2 and 8 for PVTv2-b0, no polyp-free training frames, and a 224/352-pixel cascade at test time. Each PVTv2-b2 seed took about 56 minutes on the laptop GPU. Outputs go to `runs_gpu/` and `table7.json`. The run's own configurations, training logs, per-frame scores and summaries are in [results/pvtv2](../results/pvtv2/).

To rescore without retraining, place the released checkpoints at `runs_gpu/pvtb0_s<seed>/model.pt` (from `weights/pvtv2_b0_seed<seed>/model.pt`) and `runs_gpu/pvtb2_s<seed>/model.pt` (from the [release assets](../weights/README.md#revision-checkpoints)); `run_all_gpu.py` skips training when a checkpoint exists.

Single steps, for one model and seed:

```bash
python upgrade/train.py --model pvtv2_b2_fpn --sides 224 288 352 --batch 4 --epochs 60 --seed 7 --out runs_gpu/pvtb2_s7
python upgrade/scores.py --ckpt runs_gpu/pvtb2_s7/model.pt --model pvtv2_b2_fpn --sides 224 352 \
    --images data/TestDataset/Kvasir/images --masks data/TestDataset/Kvasir/masks \
    --dataset Kvasir --tag pvtb2 --seed 7 --out runs_gpu/scores
python upgrade/scores.py --ckpt runs_gpu/pvtb2_s7/model.pt --model pvtv2_b2_fpn --sides 224 352 \
    --images data/PolypGen/images --masks data/PolypGen/masks --dataset PolypGen --tag pvtb2 --seed 7 --out runs_gpu/scores
python upgrade/analysis.py --scores runs_gpu/scores --dataset PolypGen --models pvtb2 --seeds 7 17 27 --out runs_gpu/summary/pvtb2
```

On Windows keep `--workers 2` or lower; `--workers 0` avoids worker processes entirely.
