# Reproduce the experiments

Run all commands from the repository root with the environment activated. Follow [installation](../README.md#install) first. The driver creates isolated copies under `runs/<name>/` so the saved models and reported tables remain unchanged. Use the same run name across stages. Start a new name for a new experiment. Do not run Python in optimized mode because data checks use assertions.

## 1. Check the release and replay the analysis

~~~powershell
python reproduce.py verify
python -m unittest discover -s tests -v
python reproduce.py summary --run tables
~~~

Verification checks hashes and works with Python’s standard library. The remaining commands require the listed packages. The tests include mathematical identities, skips, label mapping and independent recomputation of headline metrics. Summary replay reads existing case records and recalculates thresholds, policy comparisons, cluster intervals, the equal-budget comparator and three aggregate plots. It does not perform network inference. It checks for mean gated MobileNetV2 Dice of 0.52004986 and an alarm fraction of 100/2565. See `runs/tables/results/transfer/summary.csv` and `runs/tables/generated/`. The 2,565 decisions come from the same 855 negative frames viewed by three models.

## 2. Run one prediction

~~~powershell
python src/predict_gated.py "path/to/local.png" --model v3 --seed 7 --cpu --output runs/example
~~~

Replace the image path with a local RGB image. Omit `--cpu` to use CUDA when available. Use `--model lraspp` to switch architectures. The model key `v3` names the third project iteration, which uses a MobileNetV2 backbone. Each model supports seeds 7, 17 and 27. The script reads the corresponding cutoff from the reference thresholds table. Use a new output directory. It writes the binary mask on the evaluation grid, a nearest-neighbor display copy at source dimensions and a JSON decision record. The high-resolution input is prepared only when the model requests it. This is a research demonstration.

## 3. Re-evaluate from the eight released checkpoints

Start a workspace and obtain the original [Kvasir-SEG ZIP](../DATASETS.md). The download command is an example for Windows. On other systems save the unmodified archive at the same relative path.

~~~powershell
python reproduce.py setup --run external
Invoke-WebRequest -Uri https://datasets.simula.no/downloads/kvasir-seg.zip -OutFile runs/external/data/kvasir-seg.zip
python reproduce.py prepare --run external
python reproduce.py evaluate --run external
~~~

Preparation uses the public mirrors listed in [DATASETS.md](../DATASETS.md). Expect about 1.6 GB of range requests for PolypGen, about 120 MB for the CVC archive and the cecum images. Allow several GB for caches and derived arrays. The driver checks the Kvasir archive, the 100 cecum hashes and the paired image and mask hashes and inclusion decisions for the four external sets. The historical ColonDB reconstruction is optional and is skipped when absent.

To use an existing cache, copy `kvasir-seg.zip` and the folders `normal_cecum/`, `pg_parts/` and `cvc_public/` from an earlier prepared run into the new run’s data folder and pass `--offline` to prepare. Keep numeric chunk filenames intact. If interrupted during a download, rerun preparation in that workspace. A proxy that does not support HTTP range requests will prevent partial archive downloads.

Evaluation scores the two resolutions for each network and seed. It then computes summary tables, intervals, the random comparator, the exploratory students, hardware timings and figures. Results appear under `runs/external/results/transfer/`. The generated examples use dataset frames. Keep those local unless redistribution terms have been reviewed. To recompute only summaries after a completed evaluation, run `python reproduce.py analysis --run external`.

## 4. Retrain everything used in the revised evaluation

~~~powershell
python reproduce.py setup --run retrain --from-scratch
~~~

Save the ZIP and all three training initializations from [DATASETS.md](../DATASETS.md) in `runs/retrain/data/`. Then run the following.

~~~powershell
python reproduce.py prepare --run retrain
python reproduce.py train --run retrain
python reproduce.py evaluate --run retrain
~~~

Training fits three primary MobileNetV2 decoders and three MobileNetV3-Large LR-ASPP controls for 30 epochs each. It also fits two seed-7 student controls, one with DINOv2 supervision. It saves weights and logs separately. No network trains on external evaluation images. The original model training script also fits a historical decision head. The two-scale policy uses the base mask and its own score thresholds. To predict with freshly trained weights, invoke `python runs/retrain/src/predict_gated.py` with the same arguments as above after evaluation. This selects the new model files and thresholds together.

## 5. Software and comparability

Reference system: Python 3.9.13, torch 1.12.1+cu116, torchvision 0.13.1+cu116, NumPy 1.26.4, Pillow 9.2.0, SciPy 1.13.0, Matplotlib 3.5.2 and an NVIDIA RTX 3050 Laptop GPU. See the [PyTorch installation page](https://pytorch.org/get-started/locally/) for compatible builds. On machines without CUDA, expect substantially longer training and different timing results.

The original and regenerated results can differ with kernels, package versions and hardware. Batch-one latency includes synchronized model and decision time with already prepared tensors. Compare the same model, seed, operating rule and input grid. If a file hash fails, check the download or checkout rather than changing the expected hash. Use only trusted checkpoints. The local DINOv2 implementation is an exploratory control and has not been verified numerically against the official implementation.
