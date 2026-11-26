# Reproduction map

The paths below describe the full revised study bundle. This source release includes code, protocol files and model manifests. Checkpoints, prediction arrays and archived run records are separate study assets.

## Model inputs and targets

The web interface uses the current implementation in `tmqmg_es/` and the
checkpoint files named in `manifests/web_models.json`. Each geometry-trained
option retains the same five prescribed seeds. The xTB option is the model
trained from scratch, not the fine-tuned condition. The fine-tuning code,
weights and saved comparison records are supplied for reviewing that study,
but fine-tuning is not a third web option.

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

The review bundle stores saved evaluation results and audit records under
`revision/results/` and source hashes under `provenance/execution_manifests/`.
Both directories are omitted from this code-only checkout. For example,
`revision/build_audited_anchor_tables.py` reads the archived scores for six
ensembles on the same 7,424 test complexes to export the expanded energy
comparison. Running that script requires the corresponding archived records.
The matched energy plotting and scoring code is in
`revision/build/matched_all_models_20261030/` and its adjacent scorer file.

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
Use `git ls-files` to list the files distributed in this checkout. Contact the
maintainers through the project repository about access to archived records.
The full-study archive and MLIP supplement are preserved separately.
Licensed CSD files and extracted CSD coordinates are excluded.
Processed source tables, training coordinates, graph caches and many
full-study model binaries are not supplied in this distribution.

The study scripts retain frozen-cohort, directory, source-integrity and
one-time-execution checks. Installation does not relax them or submit jobs.
A full study reproduction requires the corresponding authorized inputs,
complete assets and documented frozen layout; changing directory checks just
to obtain a passing test is not part of this distribution. The standalone
web predictor has no such external study-data requirement.
