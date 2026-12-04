# Calling the existing Sandia, reduced 0D and hydraulic implementations

Run commands from the repository root after installation. The example is a thin caller of the existing implementations: it does not redefine a model, fit coefficients or train a network. Source data, fitted research artifacts and trained weights are obtained separately under their own access conditions. Example commands below are instructions, not a claim that new paper experiments have been executed.

## Installation dependencies

Use Python 3.10 in an isolated environment. On Windows PowerShell:

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\python -m pip install "setuptools>=65" wheel
.\.venv\Scripts\python -m pip install -r requirements-frozen.txt
.\.venv\Scripts\python -m pip install --no-build-isolation --no-deps .
.\.venv\Scripts\python examples/run_existing_models.py --help
```

On another supported shell, replace `.\.venv\Scripts\python` with that environment's Python executable. The dependency pins and original reference environment are unchanged. PyTorch 1.12.1 requires an available wheel compatible with the chosen Python/platform; a different hardware/runtime configuration is not asserted to be tested. NumPy/pandas read arrays, SciPy provides the existing physical-model functions, PyTorch loads Sandia models, and openpyxl reads the original hydraulic workbook. No new dependency is required by this example. `requirements-tested-lock.txt` retains the previously tested environment; no fresh full-suite or scientific rerun is implied by these documentation additions.

## Sandia: native irregular query steps

Prepare a new workspace from the original workbook using the existing entry point:

```text
python -m vrfb_release.cli prepare --dataset sandia --input "../inputs/Batch_Data 1.xlsx" --workspace ../sandia-workspace --components configs/components.json
```

This preprocessing command is for the reader's lawful local reproduction. It is not executed as part of the documentation finish. The prepared directory contains `SANDIA_OBSERVATIONS.csv`, `CONFIGURATION.json`, `NORMALIZATION.json` and the original one-step training windows. C/10 supports training, C/20 checkpoint selection and C/30 testing. The separate existing training call is `python -m vrfb_release.cli train --dataset sandia --model AdaPALM --seed 0 --workspace ../sandia-workspace`; it performs research training and is not a quick installation check. Weights are not distributed in this repository.

For an existing, user-authorized checkpoint, this call selects two historical measurements and eight supplied future query timestamps:

```text
python examples/run_existing_models.py sandia --workspace ../sandia-workspace --trace C_30_charge --origin-point 2 --steps 8 --seed 0 --output ../outputs/sandia-origin-2.csv
```

Use `--checkpoint` to select another trusted checkpoint with the same configuration. `--origin-point` is the prepared trace's zero-based point index, not a timestamp. Valid horizons are 1, 2, 4 and 8 native observations. The time feature is `log1p(query_interval_seconds / 1 second)`; the query grid is supplied. The current at the origin is held throughout rollout, predicted voltage is fed back, and hidden/cell states are retained. Future measured voltage, current and capacity do not enter this predictor. Recorded target current is used only by separate electrical-residual evaluation. No resampling or conversion of step count to a fixed duration is performed. The example's one-origin output is not the paper's 266-common-origin pooled statistic.

## Reduced 0D: previously identified parameters

The electrical parameter JSON uses the existing calibration output schema: a `parameters` array ordered as reference voltage (V), equivalent resistance (ohm) and effective fitted capacity (Ah). Use the retained training-only calibration record; do not substitute arbitrary parameters or recalibrate on test data. These identified artifacts are not bundled. Existing `calibrate_fixed` and `calibrate_native` functions remain available for independently authorized reproduction, but this example never calls them.

For fixed durations, prepare a CSV with `voltage,current` columns in V and A and an `origins` CSV with `origin_id`. Origins must come from the registered segmentation and common-cohort file; this thin caller checks array bounds, not experimental segment provenance. Self-built data remain restricted.

```text
python examples/run_existing_models.py reduced-fixed --dataset glazkov --observations ../inputs/glazkov-observations.csv --origins ../inputs/glazkov-common-origins.csv --parameters ../inputs/glazkov-calibration.json --steps 150 --output ../outputs/glazkov-0d.csv
python examples/run_existing_models.py reduced-native --workspace ../sandia-workspace --trace C_30_charge --origin-point 2 --steps 8 --parameters ../inputs/sandia-calibration.json --output ../outputs/sandia-0d-origin-2.csv
```

Glazkov uses 2 s, ten series cells and nominal 298.15 K; 150 steps represent 300 s. The self-built reference uses 1 s and one model cell. Fixed-duration predictions use previous-step recorded current. Sandia uses actual elapsed query times, one model cell, nominal 298.15 K and the held origin current. Measured voltage initializes the charge coordinate at the forecast origin only. The unclipped charge coordinate is integrated; clipping is applied only for the logarithmic voltage relation. There is no future-voltage reset. All physical parameters remain fixed in the example.

## Independent steady hydraulic estimates

Use the original workbook with the sheet name ` Pressure drop` (including its leading space) and a JSON object keyed by the existing reader's `configuration` identifiers. Each value contains the retained calibration coefficients `Rh_Pa_s_m3`, `a_Pa_s_m3` and `b_Pa_s2_m6`. These are fitted-artifact inputs, not new values supplied by the example.

```text
python examples/run_existing_models.py hydraulic --workbook ../inputs/hydraulic-measurements.xlsx --parameters ../inputs/hydraulic-coefficients.json --output ../outputs/hydraulic-test-estimates.csv
```

The caller uses `hydraulic_measurements`, `hydraulic_split` and `hydraulic_predict` from `baselines.py`. Sorted unique flow ranks are split within each configuration, with alternating calibration/test ranks, so equal flow values cannot cross the two sets. Only test rows are estimated; parameters must have been identified from the corresponding calibration rows. The original protocol has 15 configurations, 140 measurements, 75 calibration rows and 65 test rows. The reader converts mL/min to m3/s by division by 60,000,000. Linear resistance and quadratic coefficients refer to a zero-intercept model. This is an independent steady pressure estimate, not an Ada-PALM dynamic pressure forecast or validation on unseen configurations. It creates no artificial pressure time series.

## Outputs and evaluation scope

All example outputs require a new path. Existing files are preserved. The electrical examples save individual prediction rows without reporting new paper statistics. The hydraulic example saves the measured and estimated pressures of the existing test split. Use the existing metric definitions and matching reference population when independently evaluating results: stepwise, endpoint and cumulative errors have different denominators. Learned-model metrics are computed per seed before a mean/sample SD; deterministic 0D/hydraulic estimates are not replicated as invented seeds. Unit tests and the accepted frozen scientific evidence have not been rerun for this documentation-only amendment.
