# Oscillator-Strength Weighting Follow-up Protocol

Date frozen: 2026-08-13

Status: post-confirmatory exploratory validation-only follow-up

## 1. Purpose and scope

This follow-up tests whether the state-resolved oscillator strengths can be
improved by increasing their direct loss weight and selecting checkpoints with
a validation criterion that includes both excitation-energy and oscillator-
strength errors. The released V2 models, predictions, results, figures, and
manuscript values remain unchanged. No locked-test molecule, label,
prediction, or metric may be loaded or used in this phase.

The intervention is first evaluated for PaiNN because it is the preferred
coordinate-based model in the paper-facing analysis and requires only an XYZ
geometry and formal molecular charge. This pilot does not compare
architectures and does not authorize replacing any published V2 value.

## 2. Data and leakage controls

- Use the existing V2 identity-aware training and validation molecule IDs.
- Use the existing development-only table, split, preprocessing, and data
  fingerprint without alteration.
- The development split must not contain a `test` key.
- Gas-phase and acetone targets for each complex remain in the same partition.
- All decisions in this protocol are frozen before follow-up training.
- Follow-up artifacts are written only under
  `/scratch/ismael/tmqmg_es_data/v2_followup/oscillator_strength_v1`.
- Follow-up code runs from the separate clean Vulcan repository
  `$HOME/tmqmg_es_f_followup`; the existing V2 checkout is not modified.

## 3. Fixed model and seeds

- Architecture and inputs: the existing V2 PaiNN configuration.
- Initialization: fresh random initialization, as in the V2 PaiNN runs.
- Frozen seeds: `2737188456`, `1409281222`, `2696188251`, `3663425383`, and
  `451851728`.
- No seed may be replaced or excluded because of validation performance.

## 4. Frozen training intervention

All V2 architecture, optimizer, training-budget, target-transform, masking,
and loss settings remain unchanged except for the direct state-resolved
oscillator-strength loss weight:

- reference and predicted intensity: `log(1 + f)`;
- direct oscillator-strength loss: masked Huber loss;
- original direct oscillator-strength weight: `0.2`;
- follow-up direct oscillator-strength weight: `1.0`;
- all other loss weights: unchanged from V2.

Training uses AdamW, a maximum of 300 epochs, early-stopping patience of 40,
scheduler patience of 10, minimum score improvement of `1e-4`, and the
original PaiNN batch size and learning-rate settings.

## 5. Frozen checkpoint-selection rule

Each epoch is evaluated on the complete validation partition. Let

- `E_MAE` be the joint molecule-level MAE over both environments and all 30
  state energies; and
- `logf_MAE` be the MAE over both environments and all 30 state-resolved
  `log(1 + f)` values.

The dimensionless checkpoint score is

`0.5 * (E_MAE / 0.15 eV) + 0.5 * (logf_MAE / 0.05)`.

The selected checkpoint is the technically valid checkpoint with the lowest
score, subject to the fixed minimum improvement of `1e-4`. A checkpoint is
technically valid only when all validation state-energy predictions are
finite and lie within `(0, 15]` eV. The learning-rate scheduler and early
stopping use the same joint score.

The scales `0.15 eV` and `0.05` place the two errors on comparable numerical
scales; they are fixed here and may not be changed after training begins.

## 6. Validation-only comparison

The arithmetic mean of all five fixed-seed predictions will be compared with
the original five-seed V2 PaiNN ensemble on the same validation molecules.
The report must include:

- joint, gas-phase, and acetone `log(1 + f)` MAE;
- Spearman rank correlation for state-resolved intensities;
- raw-`f` MAE and RMSE;
- raw-`f` MAE for `f < 0.01`, `f >= 0.05`, and `f >= 0.10`;
- broadened-spectrum cosine similarity and normalized IAE;
- joint, gas-phase, and acetone state-energy MAE;
- regional band, peak, CT, and NTO metrics; and
- the signed change in every metric relative to the original V2 PaiNN
  validation ensemble.

This comparison determines tradeoffs; it does not guarantee that other
targets remain unchanged. No manuscript result will be replaced automatically.

## 7. Failure and reporting rules

A seed is a technical failure only if training produces a nonfinite loss or
gradient, no eligible checkpoint is produced, the selected checkpoint cannot
be reproduced, or the validation output violates a predefined physical or
numerical constraint. High validation error is not a technical failure.

The complete five-seed membership and every failure must be reported. Any
future test-set evaluation requires a separate written authorization and must
be labeled post-confirmatory/exploratory.
