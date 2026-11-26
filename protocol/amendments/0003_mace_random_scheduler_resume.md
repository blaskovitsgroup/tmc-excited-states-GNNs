# Amendment 0003: MACE Random Scheduler Resume

Date: 2026-07-26

## Status at the time of this record

All original and corrective training jobs had terminated, and the locked test
set had not been evaluated. Fifty of the 55 frozen model/seed runs had valid
training-and-validation reports.

Three `mace_mp_exact_random` runs were interrupted by the Vulcan 24-hour
scheduler limit before the frozen early-stopping or 300-epoch condition was
reached:

- seed `2737188456`, last completed epoch 235;
- seed `2696188251`, last completed epoch 234;
- seed `3663425383`, last completed epoch 232.

Each interrupted run retained a readable `last.pt` checkpoint, a matching
run manifest, and no final validation report. The scheduler logs explicitly
record termination due to the time limit.

Two `mace_mp_exact_pretrained` seeds are not covered by this amendment. Their
resumed training reached the selected-checkpoint validity assessment and
failed the frozen `(0, 15]` eV validation-energy rule. They remain technical
failures and will not be resumed or replaced.

## Permitted action

Section 7 of the frozen analysis protocol permits an
infrastructure-interrupted run to resume only with the identical seed,
configuration, data hashes, and software environment. Accordingly, only the
three interrupted `mace_mp_exact_random` seeds listed above may resume from
their existing `last.pt` files.

The resume retains the original optimizer and scheduler states, early-stopping
state, model parameters, fixed seed, preprocessing and split fingerprints,
hyperparameters, and maximum epoch of 300. It is a continuation of each
original run, not an additional training budget. No replacement seed or model
selection decision is introduced.

## Test-set statement

This action was decided from scheduler records, run manifests, checkpoints,
and training/validation logs. The locked test set remained unopened and
contributed no information to the decision.
