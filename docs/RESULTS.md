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
