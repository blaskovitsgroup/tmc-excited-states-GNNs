# Oscillator Follow-up Amendment 0001: Cache Isolation

Date: 2026-08-13

Status: technical amendment before any training epoch

The first submission (`479144`) terminated during data-set initialization.
The current code required cache schema 3 and preprocessing version
`tmqmg-v2-preprocess-2-undirected-graphs`, whereas the shared plain-geometry
cache at the configured path contained schema 2 and preprocessing version
`tmqmg-v2-preprocess-1`. The provenance guard rejected the cache before any
training epoch began. Dependent audit job `479145` was cancelled without
running.

No target value, validation metric, test information, model prediction, or
training result was examined in making this amendment. The failed run
directories and logs are retained under the follow-up `attempts` directory.

The only changes are operational:

1. Build a schema-3 plain-geometry development cache under
   `/scratch/ismael/tmqmg_es_data/v2_followup/oscillator_strength_v1/cache`.
2. Point the unchanged follow-up configuration to that isolated cache.
3. Make all five exact-seed training tasks depend on successful cache
   preparation.

The model, data split, seeds, loss weights, checkpoint score, training budget,
failure criteria, and validation-only reporting rules remain unchanged.
