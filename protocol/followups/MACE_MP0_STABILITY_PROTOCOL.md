# MACE-MP-0 Stability Follow-up Protocol

Date frozen: 2026-07-26

Status: post-confirmatory exploratory stability analysis

## 1. Why this follow-up exists

The completed V2 campaign used the exact MACE-MP-0-medium architecture in
randomly initialized and pretrained conditions. Three of five pretrained seeds
were valid. Two seeds failed the predeclared validation-only `(0, 15]` eV
range rule because their selected checkpoints produced extreme late-state
energies for the same validation complex, `VOVZOV`.

The complete diagnosis was made after the V2 test set had been unlocked.
Consequently, this follow-up cannot change the V2 confirmatory result and
cannot be described as a new confirmatory test. Its purpose is to determine
whether a standard, more conservative foundation-model fine-tuning procedure
produces a stable five-seed MACE-MP-0 ensemble.

## 2. Frozen scientific question

Can exact MACE-MP-0 initialization be fine-tuned for the multitask excited-
state targets without any selected checkpoint producing a nonfinite energy or
an energy outside `(0, 15]` eV on the validation partition?

The primary stability outcome is the number of valid fixed seeds. Validation
MAE is secondary. Any later test-set metric is exploratory and must be reported
alongside the unchanged V2 result.

## 3. Data and leakage controls

- Use the existing V2 training and validation molecule IDs without alteration.
- Use the existing cleaned development table and data fingerprint.
- Training commands may load only the development table and the train/validation
  split, which contains no test IDs.
- Gas-phase and acetone records of each complex remain grouped at molecule
  level.
- No test label, prediction, or metric may affect training, checkpoint
  selection, seed membership, or failure handling.

## 4. Model and initialization

- Model ID: `mace_mp0_stable_finetune`
- Foundation checkpoint: MACE-MP-0-medium, FP32
- Foundation checkpoint SHA-256:
  `854718eec598c3608e58a5fe552b472f332d9bcc0c1b8edca267e2760907c26b`
- Exact MACE architecture extracted from the checkpoint
- Cutoff: 6.0 angstrom
- MACE invariant-feature projection: 128 dimensions
- Solvent-conditioned multitask representation: 256 dimensions
- Dropout: 0.1
- All existing V2 prediction heads and loss weights remain enabled and
  unchanged.

## 5. Frozen seeds

The five seeds are:

`2737188456`, `1409281222`, `2696188251`, `3663425383`, and `451851728`.

No seed may be dropped or replaced because of validation or test performance.

## 6. Stable fine-tuning intervention

Only the optimization and checkpoint-selection procedure changes:

- New projection, attention readout, solvent conditioning, and prediction
  heads use AdamW with learning rate `2e-4`.
- The pretrained MACE core is frozen for epochs 0-4.
- Beginning at epoch 5, the MACE core is unfrozen and uses learning rate
  `1e-5`.
- The task learning rate warms linearly over epochs 0-4.
- The backbone learning rate warms linearly over epochs 5-9.
- Weight decay is `1e-5`.
- Gradient norm clipping is 5.0.
- ReduceLROnPlateau uses factor 0.5 and patience 10.
- Maximum training is 300 epochs.
- Early stopping patience is 40 epochs with minimum improvement `1e-4` eV.
- Batch size is 64.

There is no hyperparameter search. These values are frozen before submission
of the five full-data jobs.

## 7. Checkpoint selection and failures

At every epoch, predictions are made for the complete validation partition. A
checkpoint is eligible only when every gas-phase and acetone state-energy
prediction is finite and lies in `(0, 15]` eV.

The selected checkpoint is the eligible checkpoint with the lowest joint
molecule-level validation MAE, subject to the frozen `1e-4` eV minimum
improvement. An ineligible intermediate checkpoint is retained in the history
but cannot replace the selected checkpoint.

A seed is a technical failure if:

- no eligible validation checkpoint is produced;
- a training loss or gradient becomes nonfinite;
- the selected checkpoint cannot be read or reproduced;
- the selected checkpoint fails the finite/range audit; or
- an infrastructure problem cannot be resumed with the identical seed,
  configuration, data, and software environment.

High validation or test error is not a technical failure.

## 8. Ensemble and reporting

The ensemble is the arithmetic mean of every valid fixed seed. The report must
show:

- all five seed statuses;
- selected epochs and validation MAEs;
- validation prediction minima and maxima;
- checkpoint and prediction hashes;
- whether `VOVZOV` passes the range rule for every seed; and
- the ensemble validation MAE.

The original three-seed V2 MACE-MP-0 result remains unchanged. Any test
evaluation of this follow-up must be labeled post-confirmatory/exploratory and
must not replace the V2 benchmark table silently.

Clipping predictions, relaxing the 15 eV limit, replacing seeds, or selecting
members using test performance is prohibited.
