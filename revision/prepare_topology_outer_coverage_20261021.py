"""Target-free eligible-test topology inventory, without model inference."""
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import rdBase

from revision.cheap_topology import smiles_graph
from revision.structural_features import FeatureUnavailable
from tmqmg_es import config as C
from tmqmg_es.provenance import sha256_file, object_sha256


def checked_ids(eligibility, split):
    ids = eligibility['eligible_test_ids']
    # Check the requested molecule IDs against the recorded IDs before using positions to match the
    # rows.
    if len(ids) != 7424 or len(set(ids)) != 7424 or 'KADCOI' in ids:
        raise ValueError('Eligible original-test cohort changed')
    if set(ids) & set(split['train'] + split['val']):
        raise ValueError('Outer/development overlap')
    return ids


def main():
    root = Path(__file__).resolve().parents[1]
    out = root/'revision/results/topology_outer_coverage_20261021'
    if out.exists():
        raise RuntimeError('Existing inventory must not be overwritten')
    design = json.loads((root/'revision/protocol_cheap_topology_design.json').read_text())
    for relative, expected in design['input_sha256'].items():
        assert sha256_file(root/relative) == expected, relative
    eligibility = json.loads((root/'revision/protocol_test_eligibility.json').read_text())
    split = json.loads((root/'outputs/phase1/splits/development.json').read_text())
    ids = checked_ids(eligibility, split)
    identity = json.loads((root/'revision/results/cheap_topology_identity.json').read_text())
    parent_rel = 'revision/data/tmQMg_properties_and_targets.csv'
    assert sha256_file(root/parent_rel) == identity['input_sha256'][parent_rel]
    paths = [parent_rel, 'revision/protocol_test_eligibility.json',
             'revision/protocol_cheap_topology_design.json', 'outputs/phase1/splits/development.json',
             'revision/results/cheap_topology_identity.json', 'revision/cheap_topology.py',
             'revision/structural_features.py', str(Path(__file__).relative_to(root))]
    hashes = {p:sha256_file(root/p) for p in paths}
    parent = pd.read_csv(root/parent_rel, usecols=['id','smiles','charge','n_atoms','metal_center']).set_index('id', verify_integrity=True)
    rows = []
    for name in ids:
        row = parent.loc[name]
        record = dict(id=name, status='available', reason='')
        try:
            graph = smiles_graph(row['smiles'], row['charge'])
            if graph['n_nodes'] != row['n_atoms']:
                raise FeatureUnavailable('parent_atom_count_mismatch')
            if graph['node_feat'][graph['metal_index'],0] != C.SYMBOL_TO_Z[row['metal_center']]:
                raise FeatureUnavailable('parent_metal_mismatch')
            assert np.isfinite(graph['node_feat']).all()
            pairs = set(map(tuple, graph['edge_index'].T))
            assert all((b,a) in pairs for a,b in pairs)
            record.update(n_nodes=graph['n_nodes'], n_directed_edges=len(pairs))
        except (FeatureUnavailable, RuntimeError, ValueError) as exc:
            record.update(status='unavailable', reason=f'{type(exc).__name__}:{exc}')
        rows.append(record)
    assert hashes == {p:sha256_file(root/p) for p in paths}
    available = [r['id'] for r in rows if r['status']=='available']
    out.mkdir()
    pd.DataFrame(rows).to_csv(out/'coverage.csv', index=False)
    report = dict(status='completed_target_free_outer_smiles_inventory',
        eligible_count=len(ids), available_count=len(available), available_ids=available,
        available_ids_sha256=object_sha256(available), eligible_ids_sha256=object_sha256(ids),
        unavailable=[r for r in rows if r['status']!='available'],
        unavailable_reasons=dict(Counter(r['reason'] for r in rows if r['status']!='available')),
        input_sha256=hashes, coverage_sha256=sha256_file(out/'coverage.csv'),
        rdkit_version=rdBase.rdkitVersion, model_inference=False, excited_state_targets_read=False,
        outer_inference_authorized=False,
        remaining_gates=['Independent graph reconstruction and native input audit',
                         'Matched NBO source hashes and paired input coverage',
                         'Frozen executable evaluation and scoring workflow, masks and calibration',
                         'Separate scoped outer evaluation authorization before inference'],
        limits='Input coverage only; not an accuracy result or inference authorization. No repairs, exclusions based on predictions, or altered training cohorts. Supplied SMILES retain upstream DFT-geometry provenance. Existing71 plan and authorization unchanged.')
    with (out/'audit.json').open('x') as f:
        json.dump(report,f,indent=2,allow_nan=False)
    print(json.dumps({k:report[k] for k in ['status','eligible_count','available_count','unavailable_reasons']}))


if __name__=='__main__':
    main()
