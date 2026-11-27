# Reproduction map

The repository includes the evaluation records for the manuscript tables. The [download instructions](README.md#download) explain how to fetch the ten PaiNN predictor checkpoints, saved arrays for the nine-model energy comparison, and figure PDFs from Zenodo.

## Model inputs and targets

The web interface uses the current implementation in `tmqmg_es/` and the
checkpoint files named in `manifests/web_models.json`. Each geometry-trained
option retains the same five prescribed seeds. The xTB option is the model
trained from scratch. The fine-tuned condition belongs to a separate study
comparison. Its weights are outside the ten predictor checkpoints.

Both options predict the original DFT-geometry TD-DFT targets. No xTB
excited-state labels are substituted, and neither model optimizes structures.
Both predict all 30 energies and oscillator strengths in gas phase and
acetone. Regional outputs retain their masks; CT/NTO concern the qualifying
visible transition. The web page uses the band-presence prediction to flag
when those outputs are inapplicable.

## Training and analysis

`protocol/frozen_protocol.yaml` and `manifests/final_ensemble_manifest.json`
record the prescribed model settings, member identities and provenance.
`revision/protocol_xtb_training.json` describes the scratch and fine-tuned
xTB conditions, data matching, optimization budget and validation selection.
`revision/protocol_xtb_ensemble_scratch.json` identifies the deployed xTB
members and their validation calibration. The fine-tuned ensemble has a
separate protocol and is not silently substituted for the scratch model.

The descriptor implementation and feature selection are in
the `revision/` descriptor modules and their
`protocol_*descriptors*.json` / `protocol_richer_selection.json` files.
The ordered catalogue is
`manuscript/RSC_DD/descriptor_comparison_20261030/feature_catalog.csv`.
Its 2,487 molecular columns comprise 295 geometry features, 1,024 molecular
fingerprint bits, 1,024 ligand fingerprint bits, 104 ligand autocorrelations,
20 metal NBO attributes and 20 ground-state scalars. The solvent flag, when
used, is additional to that molecular-feature count. Hyperparameter and
checkpoint selection use validation data, not test errors.

## Rebuild the manuscript tables

From the root of a fresh clone, run the following with Python 3.11. These
commands use the standard library and the saved results in `revision/results/`.

```sh
python revision/build_audited_anchor_tables.py
```

Open `revision/tables/audited_anchors_20261021/energy_table.tex`. It contains
12 rows comparing six models in gas phase and acetone. The gas-phase PaiNN
row reports MAEs of **0.130 eV** across 30 states, **0.194 eV** for the first
state and **0.228 eV** for visible-peak energy. The first two values use 7,424
complexes. The visible-peak value uses 3,097 with a reference visible peak.
The exporter calls the manuscript's XGBoost (295) and XGBoost (2,487) rows
“XGBoost, geometry” and “XGBoost, structure + NBO + GS”.

The 75 inputs for this table comprise the evaluation index, two records of
paired comparisons, and 12 files for each of tasks 065–070. Each task folder
contains its run record, scores and ten audit records. The exporter checks
the recorded file hashes, cohort and paired differences. It reads the scores
already calculated from the predictions. No checkpoints are needed.

After building the first table, run the other five exporters from the same
directory. Each creates a separate folder under `revision/tables/`. The
exporters preserve existing output directories; use a new checkout for a
second run.

```sh
python revision/build_audited_auxiliary_tables.py
python revision/build_audited_peak_tables.py
python revision/build_audited_metric_context.py
python -m revision.build_audited_learning_tables
python -m revision.build_audited_ood_tables
```

## Recalculate the nine-model errors and plot

From a fresh clone, use Python 3.11 to run:

```sh
python tools/fetch_zenodo.py scoring
python -m pip install numpy==2.2.2 matplotlib==3.10.0
python revision/build/matched_all_models_20261030.py
python revision/build/matched_all_models_20261030/verify_and_plot.py
```

The scorer aligns 7,424 complexes by ID, averages predictions across five
members per model, and computes errors for 30 states in each solvent.
Open `revision/build/matched_all_models_20261030/scores.json` for the nine
models. The plotting script independently checks the errors and writes
`verification.json` beside the scores. It replaces the local copies of
`energy_complete.pdf` and `parity_matched.pdf` under
`manuscript/RSC_DD/descriptor_comparison_20261030/`. The energy figure combines
original model scores with the revised comparisons, including the revised
PaiNN value. The acetone parity plot gives MAE 0.124 eV and R² 0.973.
This calculation uses saved predictions and reference values; it requires
neither model checkpoints nor a scheduler.

## Cohorts

Training contains 59,417 complexes and validation contains 7,431. The
generalization test comparisons use the 7,424 identities allowed by
`revision/protocol_test_eligibility.json`. KADCOI remains excluded because of
the audited identity linkage; no prediction-error-based exclusion is made.
The historical test is not a fresh holdout. The 7,136-complex topology
intersection is a separate comparison and must not replace that denominator.

Geometry comparisons use matched identities within each question: 856 for
all five preparation conditions, 6,527 for the broader accepted POLAR
comparison, and 7,431 for coordinate-noise/xTB-training comparisons. Original
targets are unchanged. Failed preparation, invalid predictions and
unavailable contrasts remain in the records rather than being replaced.

## External inputs and full-study reproduction

`distribution/study_asset_availability.json` describes the selected files in
the review bundle. An `included` value of `true` refers to that bundle.
Use `git ls-files` to list the files distributed in this checkout. For the
processed benchmark tables, original split assignments and archived model fits,
follow [Download the study data from Zenodo](README.md#download-the-study-data-from-zenodo).
Licensed CSD files and extracted CSD coordinates are excluded.
Processed source tables, training coordinates, graph caches and many
full-study model binaries are not supplied in this distribution.

The study scripts retain frozen-cohort, directory, source-integrity and
one-time-execution checks. Installation does not relax them or submit jobs.
A full study reproduction requires the corresponding authorized inputs,
complete assets and documented frozen layout; changing directory checks just
to obtain a passing test is not part of this distribution. The standalone
web predictor has no such external study-data requirement.
