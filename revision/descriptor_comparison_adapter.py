"""Map audited descriptor prediction stacks to the common comparison heads."""

import numpy as np


SHAPES = {"energy": (30,), "logf": (30,), "band": (3, 2),
          "peak_energy": (3,), "peak_logf": (3,), "peak_logwidth": (3,),
          "ct": (1, 4), "nto": (2,)}


def adapt_predictions(families, ids, seeds):
    """Require ordered per-family IDs/seeds; provenance and labels are checked upstream."""
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if len(seeds) != 5 or len(set(seeds)) != 5 or not ids or len(set(ids)) != len(ids):
        raise ValueError("Five unique seeds and nonempty unique molecule IDs required")
    if set(families) != set(SHAPES):
        raise ValueError("All eight target families required")
    result = {}
    for family, tail in SHAPES.items():
        record = families[family]
        if list(record["ids"]) != list(ids) or list(record["seeds"]) != list(seeds):
            raise ValueError("Changed family molecule or seed order")
        values = np.asarray(record["prediction"], dtype=np.float64)
        if values.shape != (5, len(ids), 2, *tail) or not np.isfinite(values).all():
            raise ValueError("Wrong prediction dimensions or nonfinite values")
        if family in ("ct", "band"):
            if (np.any(values < 0) or np.any(values > 1)
                    or not np.allclose(values.sum(-1), 1, rtol=0, atol=1e-6)):
                raise ValueError("Invalid class probabilities")
            values = values[..., 1] if family == "band" else values[..., 0, :]
            key = family + "_probability"
        else:
            key = family + "_prediction"
        result[key] = values.copy()
    return result
