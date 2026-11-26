import copy

import pytest

from revision.cheap_topology_nbo_dataset import checked_sources


def inputs():
    split = {"train": ["A", "B"], "val": ["C"]}
    records = [{"id": i, "partition": p, "gml_sha256": "a" * 64}
               for p, ids in split.items() for i in ids]
    return records, split, {"train": ["B"], "val": ["C"]}


def test_matched_subset_retains_original_partitions():
    records, original, selected = inputs()
    assert set(checked_sources(records, original, selected)) == {"A", "B", "C"}


@pytest.mark.parametrize("change", ["duplicate", "missing", "partition", "hash"])
def test_invalid_source_inventory_fails(change):
    records, original, selected = inputs()
    if change == "duplicate":
        records.append(copy.deepcopy(records[0]))
    elif change == "missing":
        records.pop()
    elif change == "partition":
        records[0]["partition"] = "val"
    else:
        records[0]["gml_sha256"] = "invalid"
    with pytest.raises(ValueError):
        checked_sources(records, original, selected)


def test_selected_partition_leak_fails():
    records, original, selected = inputs()
    selected["train"].append("C")
    with pytest.raises(ValueError, match="crosses"):
        checked_sources(records, original, selected)
