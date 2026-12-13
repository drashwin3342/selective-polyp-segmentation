# Reading the results

The main study is under [results/transfer](../results/transfer/). Read [the original external evaluation plan](external_protocol.md) alongside the [reproduction instructions](REPRODUCE.md). The plan was recorded locally. It is not a registered protocol. The matched-budget analysis and the handling of contradictory labels are retrospective.

| Question | Files under results/transfer |
|---|---|
| Which frames entered the study? | PolypGen.csv, CVC-300.csv, CVC-ClinicDB.csv, CVC-ColonDB.csv |
| Did the old ColonDB pairing agree? | mapping.csv compares 380 numeric identifiers. Computing this audit again requires the historical local archive. |
| Which scores and masks were evaluated? | Files of the form `<dataset>_<model>_<seed>.csv` contain scores, mask areas, reference areas and counts of true-positive pixels. Rows follow the corresponding manifest. Cecum indices follow results/normal_split.csv. |
| What are the main outcomes? | summary.csv, byseed.csv, thresholds.csv and intervals.csv |
| How does selection compare to a random retry? | budget.csv and budget_intervals.csv |
| How sensitive are results to the calibration population? | groups.csv, leaveout.csv and conflicts.csv |
| Which examples and control models were checked? | examples.csv, students.csv and the four student per-resolution files |
| What was the cost? | v3_cost.csv, lraspp_cost.csv and timing.csv |

## Policy names

`raw160` and `raw256` use a pixel logit cutoff of zero. `low` and `high` add separate single-scale image cutoffs. `full` retries every unresolved frame. `gated` suppresses a retry when the low score is at most −2. `fixed` uses the full cascade cutoff with that same gate. `minus4` and `zero` change the rejection threshold. `peak` uses a local mean probability instead of top-logit support. The `loo` variants recalibrate on negatives outside the current sequence prefix. This sensitivity analysis reuses the external cohort.

## Units and interpretation

- Dice and intersection over union are averaged on positives. An alarm is any nonempty mask on a negative frame. Alarm and retry values are fractions. `mac` is in millions of convolution multiply–accumulates per frame in summary.csv and individual operations in the cost files. Timing is in milliseconds.
- The image grid is 160 × 160, including for the resized high-resolution logits. `hit50` is the fraction of positive frames with Dice at least 0.50. `small_dice` uses reference masks occupying less than 5% of the grid.
- The main estimates average three seeds. Paired intervals resample the sequence and center prefixes with 5,000 draws. These are coarse groups. Patient-level independence cannot be inferred from them.
- CVC results are positive-only checks. Giving each distinct source image equal weight changes some estimates. The primary analysis excludes 126 positive identifiers with empty masks from PolypGen. The sensitivity table treats them as possible negatives.
- Hardware results depend on input mix, software and device. Do not interpret the false-alarm target on calibration examples as an upper bound on errors in another hospital.

## Earlier experiments

The other results folders preserve development records for audit. The `seed7`, `v2*`, `v3*`, `lraspp*`, `control*` and `recovery_seed*` folders contain individual training logs and associated records. The `comparison_seed7`, `v3_study`, `recovery` and `dual_scale` folders cover earlier comparisons. The names v2 and v3 in source directories denote project iterations. The final article’s V2 and V3 table labels refer to the MobileNetV2 and MobileNetV3 backbones instead. Use the [checkpoint index](../weights/README.md) for the mapping. Development-only checkpoints and private archive material are outside the final release. The revised analysis is reproducible without those historical files.

## Revision experiments

The revision code is in [upgrade/](../upgrade/) and its [README](../upgrade/README.md) gives the commands. All Dice values are means over positive frames, all alarm and retry values are fractions, and `mac` is in millions of multiply–accumulates per frame unless a file says otherwise. PolypGen analyses use the same 627 positive and 855 negative frames as the main study, grouped into 29 sequence or centre groups.

| Question | File |
|---|---|
| How well does each support score separate positive from negative frames? | [results/upgrade/auroc.csv](../results/upgrade/auroc.csv) |
| What does each policy reach at a matched alarm rate (1–10%)? | [matched_alarm.csv](../results/upgrade/matched_alarm.csv) (means over seeds), [matched_alarm_ci.csv](../results/upgrade/matched_alarm_ci.csv) (difference from the high-resolution pass, 2,000 group-bootstrap replicates with thresholds re-selected in each), [operating_curves.csv](../results/upgrade/operating_curves.csv) (full threshold sweep) |
| Does Learn-then-Test calibration hold on held-out groups? | [ltt_summary.csv](../results/upgrade/ltt_summary.csv), with every fold in `ltt_folds_alpha0.05.csv` and `ltt_folds_alpha0.1.csv` (5 group folds × 5 repeats × 3 seeds; ε = 0.01, δ = 0.1) |
| How much do 50 calibration frames matter? | [calibration_noise.csv](../results/upgrade/calibration_noise.csv), 1,000 redraws per model and seed at α = 0.10 |
| How does the result depend on lesion size? | [size_strata.csv](../results/upgrade/size_strata.csv) |
| Is the cascade faster on a CPU? | [cpu_latency.csv](../results/upgrade/cpu_latency.csv), milliseconds, two-core x86 CPU, 300 frames replaying the observed retry decisions |
| Does mixed-resolution training remove the advantage? | [mixedres_protocolA.csv](../results/upgrade/mixedres_protocolA.csv) (fixed cecum calibration), [mixedres_matched_alarm.csv](../results/upgrade/mixedres_matched_alarm.csv) (`ms`: mixed resolution, `ctrl160`: 160 only, `v3`: released models), training records in [results/upgrade/training](../results/upgrade/training/) |
| PVTv2 results on the standard benchmark (manuscript Table 7) | [results/pvtv2/table7.json](../results/pvtv2/table7.json) |
| Per-frame scores of the PVTv2 models | `results/pvtv2/scores/<dataset>_<pvtb0 or pvtb2>_<seed>.csv`, the `results/transfer` schema plus `dice1_native`, `dice2_native` (Dice at the source resolution) and the native mask areas; `lo`/`hi` are the 224- and 352-pixel support scores; areas and true positives are on the 224-pixel grid. Costs per pass are in `pvtb0_cost.csv` and `pvtb2_cost.csv` (operations, not millions). |
| Matched alarm and LTT for the PVTv2 models | `results/pvtv2/summary/<pvtb0 or pvtb2>/`, same layout as `results/upgrade/` |
| PVTv2 training settings and loss curves | `results/pvtv2/training/<model>_seed<seed>/config.json` and `training.csv` |

Paths in the PVTv2 configurations were changed from Windows to forward slashes, and the mixed-resolution configurations were rewritten to relative paths after training; nothing else in them changed.
