# Ada-PALM research code

Implementation supporting **Physics-guided forecasting of operating responses in vanadium redox flow batteries over extended horizons with electrical residual assessment** (manuscript under revision).

Ada-PALM combines a recurrent temporal encoder with an electrical residual feature stream, feature-wise linear modulation, gated fusion and adaptive physical-loss weighting. The repository includes LSTM, loss-regularized Phys-LSTM, Ada-PALM, the supervised PowerRef loss, persistence, reduced zero-dimensional electrical models, component controls, sensitivity settings and independent steady hydraulic models.

The recorded results depend on the dataset, horizon and operating condition. This code does not imply that Ada-PALM outperforms persistence or a calibrated physical model on every dataset. Electrical residual consistency measures normalized power dispersion and is interpreted alongside forecasting errors; it is not complete energy conservation.

## Install and run

The reference research environment uses Python 3.10, PyTorch 1.12.1, NumPy 1.23.5 and pandas 1.5.3. Use a fresh Python 3.10 virtual environment and run these commands from the checkout root:

```text
python -m pip install "setuptools>=65" wheel
python -m pip install -r requirements-frozen.txt
python -m pip install --no-build-isolation --no-deps .
python -m pytest -q
python -m vrfb_release.cli --help
python -m vrfb_release.cli smoke --workspace ../smoke-workspace --components configs/components.json
python -m vrfb_release.cli metrics --input ../smoke-workspace/synthetic_predictions.csv --output ../smoke-workspace/recomputed.csv --current-column current --step-column step
```

The smoke command trains only on a small generated fixture and saves a clearly labelled synthetic figure, predictions and execution report. These outputs are engineering checks and must not be used as paper results. Use a new workspace when rerunning; existing experiment files are preserved. Exact operating-system/package versions and actual checks are documented in [reproduction](docs/REPRODUCTION.md).

## Research inputs and reproduction scope

The software contains the genuine revision implementations with portable paths and explicit command-line entry points. Raw data, prepared arrays, saved research trajectories, fitted private artifacts and trained weights are not bundled. Frozen-result independent verification and public accessibility are distinct: installing the code alone does not reproduce every reported number.

- Glazkov uses native 2 s voltage/current observations and cycles 1–60 / 61–80 / 81–100 for training / validation / testing. The largest evaluated duration is 300 s.
- Montiel uses experiments 1–2 / 3 / 4 and separately measured voltage, positive-electrolyte temperature and negative-electrolyte temperature at 1 s. Source data are supplied separately under their own terms.
- Sandia uses C/10 / C/20 / C/30, two historical observations and 1, 2, 4 or 8 irregular native steps. The forecast is conditioned on supplied query times and holds the origin current; future measured responses are evaluation references.
- Self-built data require authorization. Pump speed is an input in rpm; an unavailable flow calibration is not inferred. Associated raw data, initial/checkpoint weights and derived results are excluded from this software license.

Read [data sources and rights](docs/DATA_SOURCES.md), [protocols](docs/PROTOCOLS.md) and [implementation](docs/IMPLEMENTATION.md) before preparing real data. Command help covers `prepare`, `train`, `evaluate`, `train-component`, `train-sensitivity`, `evaluate-component` and `evaluate-sensitivity`. Formal training and full inference are input-dependent research operations, not part of the quick smoke check.

For the existing Sandia checkpoint/query-grid caller, reduced 0D fixed/native-time callers, and independent steady hydraulic caller, see [concrete model examples and installation prerequisites](docs/EXISTING_MODEL_EXAMPLES.md). These wrappers do not fit parameters or train models. They require separately obtained data and existing fitted parameters/checkpoints; no restricted artifact is distributed.

## Layout

| Location | Content |
|---|---|
| `src/vrfb_release/` | Actual models, losses, recursion, preprocessing, metrics, baselines and CLI |
| `configs/` | Training settings, seven weighting configurations, dataset protocols and Montiel source-file identifiers |
| `tests/` | Independent mathematical, state-update, gradient, initialization and interface checks |
| `docs/` | Data access, rights, inputs, protocols and reproduction boundaries |

## License and citation

Original code is available under the [MIT license](LICENSE). This license does not cover external data, manuscript copyright or materials that are not distributed here. Third-party software retains its own licenses; see [third-party notices](docs/THIRD_PARTY.md). Use [CITATION.cff](CITATION.cff) for this software. Version 1.0.0 is archived at [Zenodo, DOI 10.5281/zenodo.24815157](https://doi.org/10.5281/zenodo.24815157). The [GitHub release](https://github.com/Linfeng12321/Ada-PALM-VRFB-Supplementary-Materials/releases/tag/v1.0.0) and archived tag refer to commit `0f2910c13dc2de9f051efe84fa0717e0be3730b6`. Later DOI-link updates on the main branch do not alter the archived version. The associated manuscript remains under revision; no article DOI is asserted.
