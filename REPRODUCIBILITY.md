# Reproduction map

The repository includes saved evaluation results used to build tables for the manuscript and Supporting Information. The [download instructions](README.md#download) explain how to fetch the ten PaiNN predictor checkpoints, saved arrays for the nine-model energy comparison, and figure PDFs from Zenodo.

## Model inputs and targets

The local PaiNN predictor runs on your computer. In your browser, you supply
an XYZ structure and its formal charge, then select the DFT-trained or
GFN2-xTB-trained model. The local Python server uses the model code in
`tmqmg_es/` and loads the five checkpoints listed for your selection in
`manifests/web_models.json`. Each checkpoint contains the weights from one
training run, and the predictor combines all five runs into an ensemble
prediction. The GFN2-xTB option uses the ensemble trained from scratch on
xTB geometries (SI Table S36).

Both options predict the original DFT-geometry TD-DFT targets. No xTB
excited-state labels are substituted, and neither model optimizes structures.
Both predict all 30 energies and oscillator strengths in gas phase and
acetone. Regional outputs retain their masks; CT/NTO concern the qualifying
visible transition. The web page uses the band-presence prediction to flag
when those outputs are inapplicable.

## Training and analysis

`protocol/frozen_protocol.yaml` and `manifests/final_ensemble_manifest.json`
record the prescribed model settings, member identities and provenance.
`revision/protocol_xtb_training.json` describes how the xTB structures were
matched to the training data and how the from-scratch and fine-tuned runs were
initialized. Both could train for up to 300 epochs, with early stopping based
on validation energy error.
`revision/protocol_xtb_ensemble_scratch.json` lists the five xTB models used
by the predictor and records how their energy uncertainty was calibrated on
the validation set.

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

The table builder reads saved results for PaiNN, three capacity-matched graph
models (Connectivity, u-NatQ, and d-NatQ), and two XGBoost models (295 and
2,487 features). It checks that all six were evaluated on the same complexes
and verifies the reported differences between models. You can rebuild the
table without downloading model checkpoints.

After building the first table, run the other five exporters from the same
directory. Each creates a separate folder under `revision/tables/`. The
exporters preserve existing output directories; use a new checkout for a
second run.

```sh
# Oscillator strengths, charge transfer, NTO metal fractions, and band presence
python revision/build_audited_auxiliary_tables.py

# Regional peak errors in gas phase and acetone
python revision/build_audited_peak_tables.py

# Per-state R² and comparisons of predicted and reference spectra
python revision/build_audited_metric_context.py

# Effect of training-set size
python -m revision.build_audited_learning_tables

# Performance on held-out metals, charges, molecular sizes, and ligand groups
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

For manuscript Figure 4, open
`manuscript/RSC_DD/descriptor_comparison_20261030/states.pdf`. It shows the
acetone energy error for each of the 30 singlet states.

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

## Which complexes were used in each comparison?

The original split contained 59,417 training, 7,431 validation, and 7,425 test
complexes. A geometry check linked the test complex KADCOI to four training
complexes. The authors excluded it before examining the new predictions,
leaving 7,424 complexes for the revised energy comparison (SI §S1, p. 6).
Their IDs are listed in `revision/protocol_test_eligibility.json`. The revised
comparison reuses the original test partition. The separate graph-topology
comparison uses 7,136 complexes.

Figure 9a compares five geometry preparation methods on the same 856 validation
complexes. Figure 9b compares four methods on 6,527 validation complexes,
omitting UFF because it covered fewer structures. The coordinate-noise and
xTB-training comparisons use 7,431 validation complexes. All geometry
comparisons retain the original TD-DFT targets. The evaluation records
identify failed preparations, invalid predictions, and unavailable comparisons.

## External inputs and full-study reproduction

Use `git ls-files` to see which files come with the GitHub checkout. In
`distribution/study_asset_availability.json`, `included: true` means the
file was supplied in the review bundle. The README’s
[Zenodo download guide](README.md#download-the-study-data-from-zenodo) lists
the archive parts containing the processed benchmark tables, original split
assignments, and saved models.

To run the local predictor, download the ten predictor checkpoints. To
repeat training, obtain the source data and arrange the inputs as described
in `SOURCE_INPUTS.md`. The training scripts check the input files and cohort
assignments. Analyses that require licensed CSD files or extracted CSD
coordinates require separate access to those data.
