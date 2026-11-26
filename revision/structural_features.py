"""Auditable geometry, supplied-topology, RAC and metal-local NBO features."""

import ast
import networkx as nx
import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from scipy.sparse.csgraph import shortest_path

from tmqmg_es import config as C
from tmqmg_es.data.natqg import SCHEMAS
from tmqmg_es.provenance import sha256_file

METAL_Z = np.array([C.SYMBOL_TO_Z[s] for s in C.TRANSITION_METALS])
PROPERTIES = ("Z", "chi", "T", "I", "S")
NBO_KEYS = tuple(k for k in SCHEMAS["u-NatQ"]["node"] if k != "feature_atomic_number")


class FeatureUnavailable(ValueError):
    pass


# Read the specified atomic-property constants from the verified source so descriptor values use the
# recorded definitions.
def atomic_constants(vendor, protocol):
    for name, expected in protocol["molsimplify"]["files"].items():
        if sha256_file(vendor / name) != expected:
            raise ValueError("Pinned molSimplify source changed")
    # Read only the two literal property tables, without importing Open Babel
    # or allowing a geometry-perception routine to alter the supplied graph.
    tree = ast.parse((vendor / "molSimplify/Classes/globalvars.py").read_text())
    values = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            name = node.targets[0].id
            if name in ("amassdict", "endict"):
                values[name] = ast.literal_eval(node.value)
    if set(values) != {"amassdict", "endict"}:
        raise ValueError("Pinned atomic property tables not found")
    return values


# Find the single transition metal. The helper below summarizes an array by its minimum, mean, spread
# and maximum.
def unique_metal(z):
    indices = np.flatnonzero(np.isin(z, METAL_Z))
    if len(indices) != 1:
        raise FeatureUnavailable("not_exactly_one_study_metal")
    return int(indices[0])


def summaries(values, prefix):
    values = np.asarray(values, float)
    return {f"{prefix}_{stat}": float(function(values)) if len(values) else np.nan
            for stat, function in (("min", np.min), ("mean", np.mean), ("std", np.std), ("max", np.max))}


# Check atom numbers and XYZ dimensions, then center the coordinates on the metal. Distances now
# describe the metal's local environment.
def geometry_features(z, pos, charge):
    z, pos = np.asarray(z), np.asarray(pos, float)
    if (z.ndim != 1 or pos.shape != (len(z), 3) or not np.isfinite(pos).all()
            or not np.equal(z, np.round(z)).all() or np.any((z < 1) | (z > 118))):
        raise FeatureUnavailable("invalid_xyz")
    # Measure positions relative to the single metal center.
    metal = unique_metal(z)
    pt = Chem.GetPeriodicTable()
    vectors = pos - pos[metal]
    distances = np.linalg.norm(vectors, axis=1)
    other = np.arange(len(z)) != metal
    if np.any(distances[other] < .35):
        raise FeatureUnavailable("metal_atom_overlap")
    radii = np.array([pt.GetRcovalent(int(number)) for number in z])
    # Estimate the first coordination shell from distances and covalent radii.
    shell = other & (distances <= 1.25 * (radii + radii[metal]))
    # Build composition and distance summaries. Counting elements keeps two geometrically similar
    # complexes with different compositions distinguishable.
    result = {"geom_charge": float(charge), "geom_n_atoms": float(len(z)),
              "geom_n_electrons": float(z.sum() - charge),
              "geom_standard_mass": float(sum(pt.GetAtomicWeight(int(number)) for number in z))}
    result.update({f"geom_count_Z{number}": float(np.sum(z == number)) for number in range(1, 119)})
    result.update({f"geom_metal_{symbol}": float(z[metal] == C.SYMBOL_TO_Z[symbol]) for symbol in C.TRANSITION_METALS})
    result.update(summaries(distances[other], "geom_metal_radial"))
    result["geom_shell_count"] = float(shell.sum())
    result.update({f"geom_shell_Z{number}": float(np.sum(z[shell] == number)) for number in range(1, 119)})
    result.update(summaries(distances[shell], "geom_shell_distance"))
    units = vectors[shell] / distances[shell, None]
    # Keep one triangle of the angle matrix so each pair of neighbors counts once.
    angles = np.rad2deg(np.arccos(np.clip(units @ units.T, -1, 1)))[np.triu_indices(len(units), 1)]
    result.update(summaries(angles, "geom_shell_angle"))
    hist = np.histogram(np.round(angles, 8), bins=np.linspace(0, 180, 13))[0].astype(float)
    if len(angles):
        hist /= len(angles)
    result.update({f"geom_shell_angle_bin{i}": value for i, value in enumerate(hist)})
    return result


# Parse the supplied molecular structure and reconcile its atoms and charge with the expected complex
# before using its connectivity.
def supplied_molecule(smiles, expected_z, charge):
    if not isinstance(smiles, str) or not smiles.strip():
        raise FeatureUnavailable("missing_smiles")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise FeatureUnavailable("smiles_parse_failed")
    if Chem.GetFormalCharge(mol) != charge:
        raise FeatureUnavailable("smiles_charge_mismatch")
    explicit = Chem.AddHs(mol)
    z = np.array([atom.GetAtomicNum() for atom in explicit.GetAtoms()])
    if not np.array_equal(np.sort(z), np.sort(expected_z)):
        raise FeatureUnavailable("smiles_xyz_composition_mismatch")
    metal = unique_metal(z)
    adjacency = Chem.GetAdjacencyMatrix(explicit, useBO=False).astype(bool)
    np.fill_diagonal(adjacency, False)
    return mol, explicit, z, adjacency, metal


# Remove the metal to find ligand fragments. Its original neighbors identify the coordinating fragments.
def coordinating_fragments(adjacency, metal):
    graph = nx.from_numpy_array(adjacency)
    donors = set(graph.neighbors(metal))
    graph.remove_node(metal)
    fragments = []
    for component in nx.connected_components(graph):
        connecting = component & donors
        if connecting:
            indices = sorted(component)
            fragments.append((indices, [indices.index(i) for i in sorted(connecting)]))
    if not fragments:
        raise FeatureUnavailable("no_coordinating_fragment_in_supplied_graph")
    return fragments


# Assign numerical properties to atoms. These columns supply the factors used in the graph-distance
# descriptors.
def property_matrix(z, adjacency, constants):
    pt = Chem.GetPeriodicTable()
    symbols = [pt.GetElementSymbol(int(number)) for number in z]
    try:
        chi = [constants["endict"][symbol] for symbol in symbols]
        radii = [constants["amassdict"][symbol][2] for symbol in symbols]
    except KeyError as exc:
        raise FeatureUnavailable(f"missing_rac_atomic_property:{exc.args[0]}") from exc
    return np.column_stack([z, chi, adjacency.sum(1), np.ones(len(z)), radii]).astype(float)


# Combine properties of atoms separated by a given number of bonds. This distinguishes immediate
# neighbors from atoms farther away in a ligand.
def rac_primitives(adjacency, properties):
    adjacency = np.asarray(adjacency, bool)
    properties = np.asarray(properties, float)
    if (adjacency.shape != (len(properties), len(properties)) or not np.array_equal(adjacency, adjacency.T)
            or adjacency.diagonal().any() or not np.isfinite(properties).all()):
        raise ValueError("Invalid unweighted RAC graph or property matrix")
    distance = shortest_path(adjacency, directed=False, unweighted=True)
    products, differences = [], []
    # Depth counts bonds along the supplied graph. At depth zero each atom pairs with itself.
    for depth in range(4):
        shell = distance == depth
        # For each atom, sum the properties of all atoms exactly this many bonds away.
        neighbor_sum = np.einsum("ij,jk->ik", shell, properties, optimize=False)
        products.append(properties * neighbor_sum)
        differences.append(shell.sum(1)[:, None] * properties - neighbor_sum)
    return np.stack(products, axis=-1), np.stack(differences, axis=-1)


# Aggregate those correlations for the specified molecular regions and give each quantity a stable
# feature name.
def rac_features(z, adjacency, metal, constants):
    products, differences = rac_primitives(adjacency, property_matrix(z, adjacency, constants))
    fragments = coordinating_fragments(adjacency, metal)
    ligand_full, ligand_donor, ligand_diff = [], [], []
    for indices, donors in fragments:
        local_adj = adjacency[np.ix_(indices, indices)]
        local_properties = property_matrix(z[indices], local_adj, constants)
        prod, diff = rac_primitives(local_adj, local_properties)
        ligand_full.append(prod.sum(0))
        ligand_donor.append(prod[donors].mean(0))
        ligand_diff.append(diff[donors].mean(0))
    scopes = {"full": products.sum(0), "metal": products[metal],
              "ligand_full_mean": np.mean(ligand_full, 0), "ligand_donor_mean": np.mean(ligand_donor, 0)}
    result = {f"rac_{scope}_{prop}_d{depth}": float(values[i, depth])
              for scope, values in scopes.items() for i, prop in enumerate(PROPERTIES) for depth in range(4)}
    delta = {"metal": differences[metal], "ligand_donor_mean": np.mean(ligand_diff, 0)}
    result.update({f"rac_diff_{scope}_{prop}_d{depth}": float(values[i, depth])
                   for scope, values in delta.items() for i, prop in enumerate(PROPERTIES) if prop != "I" for depth in range(1, 4)})
    return result


# Count molecular substructures for the whole-complex fingerprint.
def whole_count_fingerprint(mol):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
    whole = generator.GetCountFingerprintAsNumPy(mol).astype(float)
    return {f"smiles_morgan_{i}": float(v) for i, v in enumerate(whole)}


# Cut the metal out and accumulate fingerprints for the resulting ligands. The ligand representation
# captures information separately from the whole-complex count.
def ligand_count_fingerprint(explicit, adjacency, metal):
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024, includeChirality=True)
    original_fragments = coordinating_fragments(adjacency, metal)
    # Removing the metal shifts every later atom index down by one. Match fragments in that numbering.
    wanted = {frozenset(i - (i > metal) for i in indices) for indices, _ in original_fragments}
    cut = Chem.RWMol(explicit)
    for atom in cut.GetAtoms():
        atom.SetNoImplicit(True)
    cut.RemoveAtom(metal)
    cut.UpdatePropertyCache(strict=False)
    atom_maps = []
    fragments = Chem.GetMolFrags(cut, asMols=True, sanitizeFrags=False, fragsMolAtomMapping=atom_maps)
    # Sum counts from the coordinating ligands into one fingerprint for the complex.
    ligand_counts = np.zeros(1024, dtype=float)
    seen = set()
    # Walk the inputs together. Strict pairing catches different lengths instead of silently dropping
    # trailing entries.
    for fragment, indices in zip(fragments, atom_maps, strict=True):
        key = frozenset(indices)
        if key in wanted:
            fragment.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(fragment)
            ligand_counts += generator.GetCountFingerprintAsNumPy(fragment)
            seen.add(key)
    if seen != wanted:
        raise FeatureUnavailable("ligand_fragment_mapping_failed")
    return {f"ligand_morgan_{i}": float(v) for i, v in enumerate(ligand_counts)}


# Read metal-local electronic attributes from the supplied graph. Verify molecular identity and
# charge before adding the named NBO columns.
def metal_nbo_features(gml_text, expected_id, expected_z, charge):
    graph = nx.parse_gml(gml_text.splitlines(), label=None)
    if graph.graph.get("meta_data", {}).get("id") != expected_id or graph.graph.get("feature_charge") != charge:
        raise FeatureUnavailable("nbo_id_or_charge_mismatch")
    # Read the metal node's electronic properties after checking the molecule ID and charge.
    atoms = list(graph.nodes(data=True))
    try:
        z = np.array([attributes["feature_atomic_number"] for _, attributes in atoms])
        if not np.array_equal(np.sort(z), np.sort(expected_z)):
            raise FeatureUnavailable("nbo_xyz_composition_mismatch")
        node = atoms[unique_metal(z)][1]
        values = {"metal_nbo_" + key.removeprefix("feature_"): float(node[key]) for key in NBO_KEYS}
    except KeyError as exc:
        raise FeatureUnavailable(f"missing_nbo_attribute:{exc.args[0]}") from exc
    if not np.isfinite(list(values.values())).all():
        raise FeatureUnavailable("nonfinite_nbo_attribute")
    return values
