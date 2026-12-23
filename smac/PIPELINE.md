# S-MAC training and longitudinal analysis

Run the commands from the repository root. Set `PRIVATE` to a protected working directory **outside the repository**. Use only appropriately authorised data. The pipeline starts with separate examination tables and fixed report vectors. It does not reconstruct the study cohort, generate historical report embeddings or provide fitted weights. The older GRU checkpoints are incompatible.

## Input contract

- Supply disjoint train, validation and optional external partitions. Keep all visits for each participant in one partition. Use one UTF-8 CSV per partition, with one row per examination. Supply a pseudonymous `patient_key`, `visit_date` in YYYY-MM-DD format, chronological `age` in years, `sex` and clinical measurements. Use the original column names and order of system definitions in [prepare.py](prepare.py). CSV columns may be reordered. Omitted measurements are treated as missing.
- Sex may be recorded as 男 or 1 for male and 女 or 2 for female. Missing or unrecognised values use 0.5. A separate indicator records whether sex was observed.
- For the full model supply a floating-point NPY array of shape `(number of original CSV rows, 2560)`. Match each row to the same examination **before** filtering or sorting. Verify the participant and date linkage locally. The script checks shape, finiteness and nonzero norm but cannot detect a permutation of vectors. Vectors are normalised to unit length. The historical report encoder was Qwen3-Embedding-4B. The original text assembly and encoding environment are separate from this release. For new studies, remove identifiers and direct target information and use only material available by the examination date. Inspect age-derived fields separately.
- For the no-text ablation use `--ablation no_text` in training and replace each NPY path with `-` in both commands. The numerical-only model must be trained separately.

## Fit the reference model

```sh
python -m smac.train \
  --train "$PRIVATE/train.csv" "$PRIVATE/train.npy" \
  --validation "$PRIVATE/validation.csv" "$PRIVATE/validation.npy" \
  --out "$PRIVATE/fit"
```

An eligible examination has a participant key, a valid date, an age from 18 to 110 inclusive and at least five finite numerical measurements among 75 candidate columns. Unparseable readings are missing. A recorded zero is observed. The earliest eligible row per participant contributes to fitting or validation. Source row order breaks date ties.

Training baselines determine the retained columns (at least 5% observed and more than one distinct value). The study retained 70 columns. New cohorts can retain a different set, which may be incompatible with the fixed web form. Clip each retained measurement at its training 0.5th and 99.5th percentiles, fill missing values with the clipped median, and standardise using the filled training mean and sample standard deviation. The encoder receives a separate observation mask and zeros out hidden values. The age target uses the training mean and sample standard deviation.

The primary seed is 20260914. Repeat with `--seed 20260915` and `--seed 20260916` to assess initialisation sensitivity. The model uses AdamW, batches of 256, gradient norm clipping at 5, a maximum of 70 epochs and early stopping after 10 epochs without improvement. The scheduler halves the learning rate after a plateau (patience 4, floor 0.00001). Checkpoint selection uses the lowest validation whole-body age MAE in years. The available settings for `--config` correspond to the following training choices.

| Config | Initial learning rate | Weight decay |
| --- | ---: | ---: |
| 0 | 0.0005 | 0.001 |
| 1 (study default) | 0.001 | 0.001 |
| 2 | 0.001 | 0.003 |

See [model.py](model.py) for the seven encoders, gated projections, masking, shared and system-specific branches, and loss terms. The default objective combines whole-body Huber loss, 0.30 times the mean system Huber loss, 0.05 times the mean masked reconstruction error and 0.01 times the mean squared cross-correlation penalty. An additional ablation is available with `--ablation no_shared_specific`.

## Estimate trajectories

```sh
python -m smac.longitudinal \
  --checkpoint "$PRIVATE/fit/full_20260914.pt" \
  --train "$PRIVATE/train.csv" "$PRIVATE/train.npy" \
  --validation "$PRIVATE/validation.csv" "$PRIVATE/validation.npy" \
  --external "$PRIVATE/external.csv" "$PRIVATE/external.npy" \
  --out "$PRIVATE/pace"
```

Use the same training partition as in model fitting. Omit the validation or external argument if that partition is unavailable. Resolve duplicate participant dates before this step. A frozen model predicts eight ages per valid examination. For participants with at least three valid examinations spanning at least two years, each slope is estimated by ordinary least squares with a free intercept against elapsed days divided by 365.25. Anchoring translates each curve by a constant and leaves the slope unchanged.

The reference quartiles are estimated from eligible training participants within baseline age groups 18–29, 30–39, 40–49, 50–59, 60–69 and ≥70. Slopes below P25 or above P75 are classified as decelerated or accelerated. Both boundaries belong to the typical group. The whole-body (`global`) row defines overall classification. A missing training stratum has no assigned group.

All outputs, including checkpoints, training logs, quantiles, and visit-level and person-level CSVs, must remain private. Repeated runs with the same settings reuse the same filenames. To run the synthetic checks without study files, use `python -m unittest smac.tests.test_pipeline`.

## Test disease associations

Use a local outcomes table with one row per eligible person and disease. Provide columns `patient_key`, `disease`, `case` (0 or 1), `baseline_age` in years and `sex` (M or F). Prepare eligible risk sets locally before running the model. Include people with documented outpatient follow-up, apply outcome-specific prior-record exclusions and any relevant sex restrictions, and confirm the endpoint on two distinct post-landmark outpatient dates. Include both cases and eligible non-cases. Exclude people without observed follow-up. This step starts after local clinical coding and ascertainment.

```sh
python -m smac.associations \
  --train-pace "$PRIVATE/pace/train_pace.csv" \
  --pace "$PRIVATE/pace/train_pace.csv" "$PRIVATE/pace/validation_pace.csv" \
  --outcomes "$PRIVATE/eligible_outcomes.csv" \
  --out "$PRIVATE/associations"
```

Each logistic model uses one system slope scaled to its training-set standard deviation, linear baseline age and sex where applicable. At least 20 cases and 20 non-cases are required. The script reports Wald 95% confidence intervals and applies Benjamini–Hochberg correction across the estimable system–outcome pairs in this run. These are associations with recorded diagnoses and do not identify causal effects.
