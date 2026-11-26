# Amendment 0004: Ineligible Ensemble Handling

Date: 2026-07-26

## Status at the time of this record

The locked test set had not been evaluated or loaded. Training and validation
records showed that two fixed seeds of `mace_mp_exact_pretrained` failed the
frozen selected-checkpoint validity rule. The model therefore has three valid
fixed seeds, fewer than the four required by the frozen protocol for a
confirmatory ensemble claim.

The frozen protocol also requires all preregistered models and valid seeds to
be evaluated together in the single locked-test pass. The original
implementation stopped the entire ensemble freeze when any model had fewer
than four valid seeds, which could not satisfy both requirements.

## Corrected handling

The ensemble manifest retains every preregistered model and all of its valid
fixed seeds. A model with at least four valid fixed seeds is marked
`confirmatory_eligible`. A model with one to three valid fixed seeds is marked
`descriptive_only`; its predictions and descriptive test metrics are produced
in the same one-time evaluation, but no confirmatory superiority, equivalence,
or noninferiority claim is permitted.

The preregistered MACE pretrained-versus-random comparison remains recorded
but is not tested because the pretrained ensemble is ineligible. To avoid
making the remaining hypothesis tests less conservative after observing the
validation-only seed failures, the untested comparison remains in the
three-comparison Holm family with multiplicity value `p = 1.0`.

No model, seed, checkpoint, endpoint, practical-effect threshold, bootstrap
rule, or successful comparison is added or removed.

## Test-set statement

This correction was made from the frozen minimum-seed rule and validation-only
failure records. The locked test set remained unopened and contributed no
information to the decision.
