# Follow-up Amendment 0001: Wall-Time Extension

Date: 2026-07-26

Status: adopted before any full-run validation metric was inspected

## Reason

The initial full-data array, job `128610`, requested 24 hours per seed. Earlier
MACE runs required approximately 6.1 minutes per epoch. At that observed rate,
the frozen maximum of 300 epochs could require approximately 31 hours if early
stopping did not occur. Depending on early stopping to remain inside the
scheduler allocation would create an avoidable infrastructure risk.

## Change

The scheduler wall-time request is increased from 24 to 48 hours. The epoch
budget, early stopping rule, seeds, data, model, learning rates, losses,
checkpoint-selection rule, and failure definitions remain unchanged.

Array `128610` was cancelled:

- task 0 ran for 13 minutes 50 seconds;
- task 1 ran for 11 minutes 47 seconds; and
- tasks 2-4 had not started.

Tasks 0 and 1 produced resumable development checkpoints but no final report.
They will resume from the same run directories with their serialized model,
optimizer, scheduler, epoch, history, seed, configuration hash, and data hash.
Tasks 2-4 will begin from their frozen initial conditions.

## Information used

The change was based on the prior campaign's observed epoch duration and the
already frozen 300-epoch maximum. No metric from full-array job `128610` was
inspected. No test information was used.
