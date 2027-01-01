# Derived from molecularGNN_smiles
# (https://github.com/masashitsubaki/molecularGNN_smiles),
# Copyright (c) Masashi Tsubaki, licensed under the Apache License,
# Version 2.0. This file has been modified; see LICENSE.

import numpy as np
import torch
import os
import csv
import warnings
import pickle
import random

from collections import defaultdict
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdmolops, rdMolDescriptors
from rdkit.Chem.rdPartialCharges import ComputeGasteigerCharges

from ..config import BIN_WIDTH, MZ_MAX, MZ_MIN
from ..evaluation.metrics import bin_spectrum

# RDKit's own C++-level logger, not Python warnings - floods every log in
# this codebase with "not removing hydrogen atom without neighbors" during
# AddHs() on isotope-labeled SMILES (e.g. [2H]), harmless. This module is
# This module is imported by every entry point and the logger is
# process-global, so disabling it here once covers all of them.
RDLogger.DisableLog("rdApp.warning")

# ===== Aromatic-ring descriptor =====
# Predicted peak counts are otherwise largely independent of the molecule,
# while reference peak counts vary over an order of magnitude. The
# strongest structural correlate of that mismatch is the number of
# AROMATIC rings, not the total ring count: aromatic and otherwise
# resonance-stabilised rings resist fragmentation, so such molecules give
# sparse spectra dominated by the molecular ion. Supplying the aromatic
# ring count as an explicit descriptor lets the model condition its peak
# budget on that signal directly.
# Whether the descriptor vector carries the aromatic ring count. Set from the
# model configuration by :func:`use_aromatic_ring_feature`, so the descriptor
# width here can never drift from the width the model was built for.
USE_AROMATIC_RING_FEATURE = False
MODEL_FEATURE_DIM = 9


def use_aromatic_ring_feature(enabled):
    """Select the nine- or ten-descriptor form, and return its width.

    Call this once, with ``cfg.use_aromatic_ring_feature``, before building
    any dataset. :func:`compute_features` is unaffected and always returns
    nine descriptors; only :func:`compute_model_features` changes.
    """
    global USE_AROMATIC_RING_FEATURE, MODEL_FEATURE_DIM
    USE_AROMATIC_RING_FEATURE = bool(enabled)
    MODEL_FEATURE_DIM = 10 if USE_AROMATIC_RING_FEATURE else 9
    return MODEL_FEATURE_DIM


def build_dense_target(mz_values, intensity_values, device):
    """ Bin a molecule's raw (variable-length) peak list onto the same fixed
    nominal-mass grid the evaluation metrics score against (N_BINS bins,
    MZ_MIN-MZ_MAX Da @ BIN_WIDTH Da) - the diffusion model's training target, replacing the
    old atom-count-sized slot representation. """
    dense = bin_spectrum(mz_values, [i / 1000.0 for i in intensity_values], MZ_MIN, MZ_MAX, BIN_WIDTH, agg="max")
    return torch.FloatTensor(dense).to(device)


def compute_novelty_weights(smiles_list, radius=2, n_bits=2048, k=5, cache_path=None):
    """Per-molecule training-loss weight.

    The weight is inversely proportional to how many near-duplicate
    structural neighbours a molecule has elsewhere in the training corpus,
    measured as the mean Tanimoto similarity to its ``k`` nearest
    neighbours over Morgan/ECFP fingerprints. Under a random partition the
    model can otherwise lean on peaks shared by large clusters of
    near-identical training molecules; down-weighting those clusters
    discourages that shortcut. Cached, since the pairwise similarity is
    O(n^2) and only has to be paid once per training set.
    """
    if cache_path and os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    from rdkit.Chem import AllChem, DataStructs

    fps, valid_smiles = [], []
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=n_bits))
        valid_smiles.append(smi)

    weights = {}
    for i, smi in enumerate(valid_smiles):
        others = fps[:i] + fps[i + 1:]
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], others) if others else []
        top_k = sorted(sims, reverse=True)[:k]
        density = (sum(top_k) / len(top_k)) if top_k else 0.0
        weights[smi] = 1.0 / (density + 0.1)  # +0.1 floor: caps the weight for total outliers

    mean_w = (sum(weights.values()) / len(weights)) if weights else 1.0
    if mean_w > 0:
        weights = {s: w / mean_w for s, w in weights.items()}  # mean 1 -> overall loss scale unchanged

    if cache_path:
        os.makedirs(os.path.dirname(cache_path), exist_ok=True)
        with open(cache_path, "wb") as f:
            pickle.dump(weights, f)
    return weights


def set_seed(seed=1234):
    """Seed every source of randomness in the pipeline.

    cudnn.deterministic and cudnn.benchmark are set alongside
    torch.use_deterministic_algorithms. warn_only=True is deliberate: the
    model's ops have not
    been individually audited for deterministic implementations, and a
    strict (warn_only=False) setting would hard-crash training on the first
    unsupported op instead of completing a run - warnings here are the
    record of what remains nondeterministic, surfaced without blocking
    every training run to obtain it.
    CUBLAS_WORKSPACE_CONFIG (required for cuBLAS determinism specifically)
    cannot be set reliably from here - it must be exported in the shell
    BEFORE the python process starts, since it has no effect once a CUDA
    context exists. Export CUBLAS_WORKSPACE_CONFIG=:4096:8 before launching
    scripts/train.py or scripts/evaluate.py; the warning below fires when it
    is missing.
    """
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True  # for reproducibility
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    if torch.cuda.is_available():
        # The fused attention backends pick a nondeterministic reduction order;
        # the math backend does not. Without this, two GPU runs of one seed
        # diverge from the first epoch.
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        print("[WARN] CUBLAS_WORKSPACE_CONFIG is not set to a cuBLAS-deterministic "
              "value (:4096:8 or :16:8) - cuBLAS ops may still be nondeterministic "
              "even with use_deterministic_algorithms(True). Export it before "
              "launching this process, e.g. CUBLAS_WORKSPACE_CONFIG=:4096:8 python train.py ...")


def compute_features(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        print(f"[WARNING] Invalid SMILES skipped: {smiles}")
        return None

    with warnings.catch_warnings(record=True) as w:
        mol = Chem.AddHs(mol)
        for warn in w:
            print(f"[RDKit Warning] {warn.message}")

    try:
        num_atoms = mol.GetNumAtoms()
        num_bonds = mol.GetNumBonds()
        logp = Descriptors.MolLogP(mol)
        mol_weight = Descriptors.MolWt(mol)
        hbd = Descriptors.NumHDonors(mol)
        hba = Descriptors.NumHAcceptors(mol)
        rotatable_bonds = Descriptors.NumRotatableBonds(mol)
        tpsa = Descriptors.TPSA(mol)
        ring_count = Descriptors.RingCount(mol)

        feature_values = [
            num_atoms, num_bonds, mol_weight, logp,
            hbd, hba, rotatable_bonds, tpsa, ring_count
        ]

        # Guard against NaN descriptors.
        if any(np.isnan(f) or np.isinf(f) for f in feature_values):
            print(f"[WARNING] NaN or Inf in features for SMILES: {smiles}")
            return None

        return feature_values

    except Exception as e:
        print(f"[ERROR] Failed computing features for {smiles}: {e}")
        return None


def compute_model_features(smiles):
    """The descriptor vector the model consumes.

    This is :func:`compute_features` plus, when the aromatic-ring feature
    is enabled, one extra molecule-level scalar (the aromatic ring count),
    giving ten descriptors instead of nine. It wraps
    :func:`compute_features` rather than changing it, so the nine-descriptor
    form stays available unchanged.
    """
    feature_values = compute_features(smiles)
    if feature_values is None or not USE_AROMATIC_RING_FEATURE:
        return feature_values
    mol = Chem.MolFromSmiles(smiles)
    num_aromatic_rings = float(rdMolDescriptors.CalcNumAromaticRings(mol)) if mol is not None else 0.0
    return feature_values + [num_aromatic_rings]


def preprocess_data(file_path, N_outputs):
    """Load the spectra, keeping every peak and padding short ones."""
    data = []
    grouped_data = defaultdict(list)

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            tokens = line.strip().split()
            smiles, mz, intensity, dependency = tokens[0], float(tokens[1]), float(tokens[2]), float(tokens[3])
            grouped_data[smiles].append((mz, intensity, dependency))

    formatted_data = []
    for smiles, values in grouped_data.items():
        values = sorted(values, key=lambda x: x[1], reverse=True)

        # Pad when there are fewer peaks than requested.
        if len(values) < N_outputs:
            values += [(0.0, 0.0, 0.0)] * (N_outputs - len(values))

        # Keep every peak when there are more than requested.
        mz_values, intensity_values, dependency_values = zip(*values)

        mz_values = list(mz_values)
        intensity_values = list(intensity_values)
        dependency_values = list(dependency_values)

        formatted_data.append((smiles, mz_values, intensity_values, dependency_values))

    return formatted_data



def compute_murcko_scaffold(smiles):
    """ Bemis-Murcko scaffold as a canonical SMILES string (None if unparsable). """
    from rdkit.Chem.Scaffolds import MurckoScaffold
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    try:
        scaffold_mol = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(scaffold_mol, canonical=True)
    except Exception:
        return None


#: Seed for every partition draw. Deliberately independent of the training
#: seed: changing --seed re-initialises and re-samples the model but must
#: leave the molecule assignment untouched, so seeds stay comparable.
SPLIT_SEED = 1234


def split_dataset_scaffold(data, dataset_name, cache_dir="output/splits", train_ratio=0.8, val_ratio=0.1, seed=SPLIT_SEED):
    """ Bemis-Murcko scaffold split: whole scaffold groups (not individual
    molecules) are assigned to train/val/test, so no scaffold appears on
    both sides. Groups are shuffled (fixed seed) then filled greedily,
    largest-first, into train/val/test until each target molecule-count is
    reached. Cached identically to split_dataset_fixed(). """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{dataset_name}_scaffold_split.pkl")

    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            print(f"Scaffold split loaded from cache: {cache_path}")
            return pickle.load(f)

    scaffold_groups = defaultdict(list)
    n_unparsable = 0
    for entry in data:
        smiles = entry[0]
        scaffold = compute_murcko_scaffold(smiles)
        if scaffold is None:
            n_unparsable += 1
            scaffold = f"__unparsable__{smiles}"  # keep as its own singleton group
        scaffold_groups[scaffold].append(entry)

    rng = np.random.RandomState(seed)
    group_keys = list(scaffold_groups.keys())
    rng.shuffle(group_keys)
    # Largest scaffold groups first (standard scaffold-split heuristic), but
    # shuffled within same-size groups since group_keys was pre-shuffled.
    group_keys.sort(key=lambda k: len(scaffold_groups[k]), reverse=True)

    n_total = len(data)
    n_train_target = int(n_total * train_ratio)
    n_val_target = int(n_total * val_ratio)

    train_data, val_data, test_data = [], [], []
    for key in group_keys:
        group = scaffold_groups[key]
        if len(train_data) < n_train_target:
            train_data.extend(group)
        elif len(val_data) < n_val_target:
            val_data.extend(group)
        else:
            test_data.extend(group)

    print(f"[Scaffold split] {len(scaffold_groups)} scaffold groups "
          f"({n_unparsable} unparsable SMILES treated as singleton groups)")
    print(f"[Scaffold split] train={len(train_data)} val={len(val_data)} test={len(test_data)}")

    with open(cache_path, "wb") as f:
        pickle.dump((train_data, val_data, test_data), f)
        print(f"Scaffold split saved to cache: {cache_path}")

    return train_data, val_data, test_data


def split_dataset_cluster(data, dataset_name, cache_dir="output/splits", train_ratio=0.8, val_ratio=0.1,
                           cutoff=0.4, seed=SPLIT_SEED):
    """ Butina (Tanimoto-distance) cluster split - a second, independent
    structural-generalization benchmark alongside split_dataset_scaffold,
    standard in molecular ML (e.g. MoleculeNet-style cluster splits)
    precisely because it stresses a DIFFERENT axis than Bemis-Murcko
    scaffolds: two molecules can share no Murcko scaffold at all (e.g. one
    aromatic, one aliphatic) yet be near-duplicates by whole-molecule
    Tanimoto similarity, or share an identical scaffold while being very
    dissimilar overall (large, unrelated substituents). Whole clusters
    (not individual molecules) are confined to one side, exactly like
    split_dataset_scaffold, so no near-duplicate of a test molecule
    (cutoff=0.4 Tanimoto distance, i.e. >=0.6 similarity) leaks into train.
    Same Morgan/ECFP fingerprint convention as compute_novelty_weights
    (radius=2, 2048 bits) for consistency within this file. O(n^2) pairwise
    similarity, cached like every other split here since it's a one-time
    cost per training set. """
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{dataset_name}_cluster_split.pkl")

    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            print(f"Cluster split loaded from cache: {cache_path}")
            return pickle.load(f)

    from rdkit.Chem import AllChem, DataStructs
    from rdkit.ML.Cluster import Butina

    fps, valid_entries = [], []
    n_unparsable = 0
    for entry in data:
        smiles = entry[0]
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            n_unparsable += 1
            continue
        fps.append(AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=2048))
        valid_entries.append(entry)

    n = len(fps)
    dists = []
    for i in range(1, n):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        dists.extend(1.0 - s for s in sims)
    raw_clusters = Butina.ClusterData(dists, n, cutoff, isDistData=True)

    cluster_groups = [[valid_entries[idx] for idx in cluster] for cluster in raw_clusters]

    rng = np.random.RandomState(seed)
    order = list(range(len(cluster_groups)))
    rng.shuffle(order)
    # Largest clusters first (same greedy heuristic as split_dataset_scaffold),
    # shuffled within same-size groups since order was pre-shuffled.
    order.sort(key=lambda i: len(cluster_groups[i]), reverse=True)

    n_total = len(valid_entries)
    n_train_target = int(n_total * train_ratio)
    n_val_target = int(n_total * val_ratio)

    train_data, val_data, test_data = [], [], []
    for i in order:
        group = cluster_groups[i]
        if len(train_data) < n_train_target:
            train_data.extend(group)
        elif len(val_data) < n_val_target:
            val_data.extend(group)
        else:
            test_data.extend(group)

    print(f"[Cluster split] {len(cluster_groups)} Tanimoto clusters (cutoff={cutoff}) "
          f"({n_unparsable} unparsable SMILES dropped)")
    print(f"[Cluster split] train={len(train_data)} val={len(val_data)} test={len(test_data)}")

    with open(cache_path, "wb") as f:
        pickle.dump((train_data, val_data, test_data), f)
        print(f"Cluster split saved to cache: {cache_path}")

    return train_data, val_data, test_data


def split_dataset_fixed(data, dataset_name, cache_dir="output/splits", train_ratio=0.8, val_ratio=0.1):
    os.makedirs(cache_dir, exist_ok=True)
    cache_path = os.path.join(cache_dir, f"{dataset_name}_split.pkl")

    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            print(f"Split loaded from cache: {cache_path}")
            return pickle.load(f)

    # Drawn from a generator of its own, exactly like split_dataset_scaffold
    # and split_dataset_cluster. np.random.seed() here would reset the global
    # NumPy stream that set_seed() had just keyed to the training seed, so a
    # run launched with --seed 7 would continue under a seed-1234 stream.
    # RandomState(SPLIT_SEED).shuffle reproduces the permutation the global
    # form drew, so the cached partitions are unchanged.
    rng = np.random.RandomState(SPLIT_SEED)
    data = list(data)
    rng.shuffle(data)

    train_size = int(len(data) * train_ratio)
    val_size = int(len(data) * val_ratio)

    train_data = data[:train_size]
    val_data = data[train_size:train_size + val_size]
    test_data = data[train_size + val_size:]

    with open(cache_path, "wb") as f:
        pickle.dump((train_data, val_data, test_data), f)
        print(f"Split saved to cache: {cache_path}")

    return train_data, val_data, test_data


class FrozenVocab(dict):
    """Train-only vocabulary lookup for atom/bond/fingerprint symbols.

    A plain `defaultdict(lambda: len(dict))` keeps growing whenever a
    molecule outside the training split introduces an atom, bond or
    substructure never seen during training, silently giving every such
    symbol its own dedicated embedding row instead of a shared "unknown"
    slot -- which leaks information about the held-out data into the
    encoding. A wrapped instance is built from a train-only
    mapping and never mutates: any key present at construction time returns
    its frozen index; anything else - a val/test-only symbol, or a genuinely
    novel molecule at inference time - returns the same
    single `unk_index`, appended one past the real vocabulary
    (`unk_index == len(mapping)`), instead of growing.

    `__contains__` always returns True so the `if x not in d: d[x] = ...`
    growth idiom used by create_atoms() never attempts an insert;
    `__missing__` and the overridden `setdefault` route any miss to
    `unk_index` instead of raising or growing. No caller in the featurisation
    pipeline needs `in` to report a genuine miss for these three dicts outside
    that growth idiom.
    """

    def __init__(self, mapping):
        super().__init__(mapping)
        self.unk_index = len(mapping)

    def __contains__(self, key):
        return True

    def __missing__(self, key):
        return self.unk_index

    def setdefault(self, key, default=None):
        return dict.get(self, key, self.unk_index)

    def __setitem__(self, key, value):
        # Unreachable from the featurisation pipeline: create_atoms() is
        # short-circuited by __contains__ above, and create_bond_dict() and
        # create_fingerprints() mutate only through setdefault(). Raising
        # rather than silently ignoring the write is deliberate - a caller
        # that assigns directly assumes a growing vocabulary, and that should
        # fail here instead of producing a wrong-sized embedding table later.
        raise TypeError(
            f"FrozenVocab is immutable (attempted to set {key!r}={value!r}); "
            "unseen keys should read as unk_index via __getitem__/setdefault, not be inserted."
        )


def create_atoms(mol, atom_dict):
    """Extract and index the molecule's atom types."""
    atoms = [a.GetSymbol() for a in mol.GetAtoms()]
    atom_indices = []
    for atom in atoms:
        if atom not in atom_dict:
            atom_dict[atom] = len(atom_dict)
        atom_indices.append(atom_dict[atom])
    return np.array(atom_indices)


def create_bond_dict(mol, bond_dict):
    """Index the molecule's bond types."""
    bond_info = defaultdict(list)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bond_type = bond_dict.setdefault(str(b.GetBondType()), len(bond_dict))
        bond_info[i].append((j, bond_type))
        bond_info[j].append((i, bond_type))
    return bond_info


def create_fingerprints(radius, atoms, bond_info, fingerprint_dict, edge_dict, N_fingerprints=20000):
    if len(atoms) == 1 or radius == 0:
        fingerprints = [fingerprint_dict.setdefault(a, min(len(fingerprint_dict), N_fingerprints - 1)) for a in atoms]
    else:
        nodes = atoms
        for _ in range(radius):
            new_nodes = []
            for i in range(len(nodes)):
                neighbors = [(nodes[j], bond) for j, bond in bond_info.get(i, [])]
                fingerprint = (nodes[i], tuple(sorted(neighbors)))
                fingerprint_index = fingerprint_dict.setdefault(fingerprint, len(fingerprint_dict))
                fingerprint_index = min(fingerprint_index, N_fingerprints - 1)  # stay inside the table
                new_nodes.append(fingerprint_index)
            nodes = new_nodes

        fingerprints = nodes

    return np.array(fingerprints)


def create_datasets(dataset_name, radius, device, N_outputs=5, checkpoint_dir="output/checkpoint", split_mode="random"):
    """Preprocess the dataset into tensors.
    split_mode="random" (default): SMILES-level random split (split_dataset_fixed),
      cached to output/splits/{dataset_name}_split.pkl.
    split_mode="scaffold": Bemis-Murcko scaffold split (split_dataset_scaffold),
      cached to output/splits/{dataset_name}_scaffold_split.pkl - whole
      scaffolds are confined to one side, so the held-out molecules share
      no scaffold with any training molecule.
    """
    fingerprint_dict_path = os.path.join(checkpoint_dir, 'fingerprint_dict.pth')
    os.makedirs(checkpoint_dir, exist_ok=True)
    fingerprint_dict = defaultdict(lambda: len(fingerprint_dict))

    atom_dict = defaultdict(lambda: len(atom_dict))
    bond_dict = defaultdict(lambda: len(bond_dict))
    edge_dict = defaultdict(lambda: len(edge_dict))

    def create_dataset_from_list(data_list, split_name="train"):
        dataset = []
        print(f"\n[INFO] {split_name} split SMILES (raw): {len(data_list)}")

        for smiles, mz_values, intensity_values, dependency_values in data_list:
            if len(mz_values) == 0:
                continue

            mol_features = compute_model_features(smiles)
            if mol_features is None:
                # Skip SMILES whose descriptors cannot be computed.
                continue

            mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
            atoms = create_atoms(mol, atom_dict)
            bond_info = create_bond_dict(mol, bond_dict)
            fingerprints = create_fingerprints(radius, atoms, bond_info, fingerprint_dict, edge_dict)

            adjacency = Chem.GetAdjacencyMatrix(mol)
            adjacency = torch.FloatTensor(adjacency).to(device)

            fingerprints_tensor = torch.LongTensor(fingerprints).to(device)
            mz_tensor = torch.FloatTensor(mz_values).to(device)
            intensity_tensor = torch.FloatTensor([i / 1000.0 for i in intensity_values]).to(device)
            dependency_tensor = torch.FloatTensor(dependency_values).to(device)
            dense_target_tensor = build_dense_target(mz_values, intensity_values, device)

            molecular_sizes = torch.tensor([fingerprints_tensor.shape[0]], device=device)
            feature_tensor = torch.FloatTensor(mol_features).to(device)

            dataset.append((
                smiles,
                fingerprints_tensor,
                adjacency,
                molecular_sizes,
                mz_tensor,
                intensity_tensor,
                dependency_tensor,
                feature_tensor,
                dense_target_tensor
            ))

        print(f"[INFO] {split_name} split valid samples (after tensor conversion): {len(dataset)}")
        return dataset

    # (1) Load the training text and group by SMILES.
    train_data_raw = preprocess_data(f'data/{dataset_name}/data_train.txt', N_outputs=N_outputs)

    # (2) Deterministic train/val/test split, keyed by SMILES.
    if split_mode == "scaffold":
        train_data, val_data, test_data = split_dataset_scaffold(
            train_data_raw, dataset_name=dataset_name, cache_dir="output/splits",
            train_ratio=0.8, val_ratio=0.1,
        )
    elif split_mode == "cluster":
        train_data, val_data, test_data = split_dataset_cluster(
            train_data_raw, dataset_name=dataset_name, cache_dir="output/splits",
            train_ratio=0.8, val_ratio=0.1,
        )
    elif split_mode == "random":
        train_data, val_data, test_data = split_dataset_fixed(
            train_data_raw,
            dataset_name=dataset_name,
            cache_dir="output/splits",
            train_ratio=0.8,
            val_ratio=0.1
        )
    else:
        raise ValueError(f"Unknown split_mode={split_mode!r}, expected 'random', 'scaffold', or 'cluster'")

    # Report the per-split SMILES counts.
    print("\n[SPLIT INFO] (by SMILES)")
    print(f"  Train SMILES: {len(train_data)}")
    print(f"  Val   SMILES: {len(val_data)}")
    print(f"  Test  SMILES: {len(test_data)}")

    # (3) Tensor conversion. Only the training split may grow the vocabularies.
    dataset_train = create_dataset_from_list(train_data, split_name="train")

    # Freeze the vocabulary here, built from the TRAINING split only, before
    # validation or test ever touch it. Letting these dicts grow through the
    # held-out splits would give every unseen atom, bond or substructure its
    # own embedding row instead of a shared UNK slot (see FrozenVocab's
    # docstring above create_atoms()). create_dataset_from_list() never
    # assigns these names locally - it only reads the closed-over dicts - so
    # reassigning them here is sufficient for the val/test calls below to see
    # the frozen versions.
    fingerprint_dict = FrozenVocab(dict(fingerprint_dict))
    atom_dict = FrozenVocab(dict(atom_dict))
    bond_dict = FrozenVocab(dict(bond_dict))
    edge_dict = FrozenVocab(dict(edge_dict))  # never actually grows (create_fingerprints doesn't touch it) - frozen only for consistency

    dataset_val   = create_dataset_from_list(val_data,   split_name="val")

    # (4) The test set is built separately, from the held-out file.
    test_data_raw = preprocess_data(f'data/{dataset_name}/data_test.txt', N_outputs=N_outputs)
    dataset_test  = create_dataset_from_list(test_data_raw, split_name="test")

    # Persist the vocabularies built from the TRAINING split only; the
    # validation and test splits never modify them. Any later stage must
    # reuse these exact mappings, since rebuilding them would assign
    # different indices than training used.
    torch.save(dict(fingerprint_dict), fingerprint_dict_path)
    torch.save(dict(atom_dict), os.path.join(checkpoint_dir, 'atom_dict.pth'))
    torch.save(dict(bond_dict), os.path.join(checkpoint_dir, 'bond_dict.pth'))
    torch.save(dict(edge_dict), os.path.join(checkpoint_dir, 'edge_dict.pth'))
    print(f"\nsaved fingerprint_dict/atom_dict/bond_dict/edge_dict: {checkpoint_dir}")

    N_fingerprints = len(fingerprint_dict)
    print('N_fingerprints:', N_fingerprints)

    return dataset_train, dataset_val, dataset_test, N_fingerprints, atom_dict


def create_split_test_dataset(
    dataset_name: str,
    radius: int,
    device,
    N_outputs: int = 5,
    checkpoint_dir: str = "output/checkpoint",
    split_mode: str = "random",
    partition: str = "test",
):
    """
    Collects the SMILES assigned to the 'test' partition and builds the
    corresponding tensor dataset.

    - The atom, bond, edge and fingerprint vocabularies saved during
      training are reused unchanged. Rebuilding them here would assign
      different indices than training used, so every fingerprint lookup
      at evaluation time would refer to a different substructure.
    - The split assignment is read from the cache file for the requested
      partitioning scheme.
    """
    from collections import defaultdict

    # --- 1) Load the vocabularies saved during training ---
    fingerprint_dict_path = os.path.join(checkpoint_dir, "fingerprint_dict.pth")
    fp_dict_loaded = load_fingerprint_dict(fingerprint_dict_path)

    if fp_dict_loaded is None:
        # Fail loudly rather than silently rebuilding a different vocabulary.
        raise RuntimeError(
            f"[create_split_test_dataset] fingerprint_dict not found at {fingerprint_dict_path}. "
            "run create_datasets() first so the vocabularies are saved."
        )

    # Wrap the loaded dictionaries in FrozenVocab. A growing defaultdict
    # would extend the vocabulary every time evaluation met a substructure
    # unseen in training, which leaks test information into the encoding.
    # FrozenVocab never grows: every unseen entry maps to one shared UNK
    # slot.
    fingerprint_dict = FrozenVocab(fp_dict_loaded)
    N_fingerprints = len(fp_dict_loaded) + 1  # +1 for FrozenVocab's shared UNK slot

    atom_dict_loaded = _load_dict_generic(os.path.join(checkpoint_dir, "atom_dict.pth"), "atom_dict")
    bond_dict_loaded = _load_dict_generic(os.path.join(checkpoint_dir, "bond_dict.pth"), "bond_dict")
    edge_dict_loaded = _load_dict_generic(os.path.join(checkpoint_dir, "edge_dict.pth"), "edge_dict")
    atom_dict = FrozenVocab(atom_dict_loaded or {})
    bond_dict = FrozenVocab(bond_dict_loaded or {})
    edge_dict = FrozenVocab(edge_dict_loaded or {})

    # --- 2) Re-read the split assignment from cache ---
    train_data_raw = preprocess_data(
        f"data/{dataset_name}/data_train.txt",
        N_outputs=N_outputs,
    )

    if split_mode == "scaffold":
        train_data, val_data, test_data = split_dataset_scaffold(
            train_data_raw, dataset_name=dataset_name, cache_dir="output/splits",
            train_ratio=0.8, val_ratio=0.1,
        )
    elif split_mode == "cluster":
        train_data, val_data, test_data = split_dataset_cluster(
            train_data_raw, dataset_name=dataset_name, cache_dir="output/splits",
            train_ratio=0.8, val_ratio=0.1,
        )
    elif split_mode == "random":
        train_data, val_data, test_data = split_dataset_fixed(
            train_data_raw,
            dataset_name=dataset_name,
            cache_dir="output/splits",
            train_ratio=0.8,
            val_ratio=0.1,
        )
    else:
        raise ValueError(f"Unknown split_mode={split_mode!r}, expected 'random', 'scaffold', or 'cluster'")

    print("\n[SPLIT INFO - from cache] (by SMILES)")
    print(f"  Train SMILES: {len(train_data)}")
    print(f"  Val   SMILES: {len(val_data)}")
    print(f"  Test  SMILES: {len(test_data)}  <-- used for this evaluation")

    # --- 3) Convert the test molecules to tensors ---
    def _create_dataset_from_list(data_list, split_name="test_split"):
        dataset = []
        print(f"\n[INFO] {split_name} split valid SMILES (raw): {len(data_list)}")

        for smiles, mz_values, intensity_values, dependency_values in data_list:
            if len(mz_values) == 0:
                continue

            mol_features = compute_model_features(smiles)
            if mol_features is None:
                # Skip SMILES whose descriptors cannot be computed.
                continue

            mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
            atoms = create_atoms(mol, atom_dict)
            bond_info = create_bond_dict(mol, bond_dict)

            # Use the vocabulary size recorded at training time.
            fingerprints = create_fingerprints(
                radius,
                atoms,
                bond_info,
                fingerprint_dict,
                edge_dict,
                N_fingerprints=N_fingerprints,
            )

            adjacency = Chem.GetAdjacencyMatrix(mol)
            adjacency = torch.FloatTensor(adjacency).to(device)

            fingerprints_tensor = torch.LongTensor(fingerprints).to(device)
            mz_tensor = torch.FloatTensor(mz_values).to(device)
            intensity_tensor = torch.FloatTensor([i / 1000.0 for i in intensity_values]).to(device)
            dependency_tensor = torch.FloatTensor(dependency_values).to(device)
            dense_target_tensor = build_dense_target(mz_values, intensity_values, device)

            molecular_sizes = torch.tensor([fingerprints_tensor.shape[0]], device=device)
            feature_tensor = torch.FloatTensor(mol_features).to(device)

            dataset.append(
                (
                    smiles,
                    fingerprints_tensor,
                    adjacency,
                    molecular_sizes,
                    mz_tensor,
                    intensity_tensor,
                    dependency_tensor,
                    feature_tensor,
                    dense_target_tensor,
                )
            )

        print(f"[INFO] {split_name} split valid samples after tensor conversion: {len(dataset)}")
        return dataset

    # partition="val" is used by eval/fit_intensity_calibration.py to fit a
    # post-hoc intensity recalibration on the validation split without ever
    # touching the test split - keeps calibration-fitting leakage-free the
    # same way checkpoint selection already is. Every existing caller keeps
    # the original test-set behavior via the default.
    partition_data = {"test": test_data, "val": val_data, "train": train_data}[partition]
    dataset_split = _create_dataset_from_list(partition_data, split_name=f"{partition}_split")

    return dataset_split, N_fingerprints


def create_dataset_from_file(file_path: str, radius: int, device, checkpoint_dir: str, N_outputs: int = 5):
    """ Builds a tensor dataset from an ARBITRARY peak-rows file (not
    hardcoded to data/<dataset>/data_test.txt), reusing the fingerprint_dict
    / atom_dict / bond_dict / edge_dict persisted at training time (same
    correctness requirement as create_split_test_dataset() - see its
    docstring). Used for evaluating on any ad hoc file without needing a
    dedicated dataset directory.
    """
    from collections import defaultdict

    fingerprint_dict_path = os.path.join(checkpoint_dir, "fingerprint_dict.pth")
    fp_dict_loaded = load_fingerprint_dict(fingerprint_dict_path)
    if fp_dict_loaded is None:
        raise RuntimeError(f"[create_dataset_from_file] fingerprint_dict not found at {fingerprint_dict_path}")
    # FrozenVocab, not a growing defaultdict - see FrozenVocab's docstring.
    # This file's molecules are exactly the post-training-time input that
    # must not be allowed to extend the vocabulary.
    fingerprint_dict = FrozenVocab(fp_dict_loaded)
    N_fingerprints = len(fp_dict_loaded) + 1  # +1: FrozenVocab's shared UNK slot

    atom_dict_loaded = _load_dict_generic(os.path.join(checkpoint_dir, "atom_dict.pth"), "atom_dict")
    bond_dict_loaded = _load_dict_generic(os.path.join(checkpoint_dir, "bond_dict.pth"), "bond_dict")
    edge_dict_loaded = _load_dict_generic(os.path.join(checkpoint_dir, "edge_dict.pth"), "edge_dict")
    atom_dict = FrozenVocab(atom_dict_loaded or {})
    bond_dict = FrozenVocab(bond_dict_loaded or {})
    edge_dict = FrozenVocab(edge_dict_loaded or {})

    data_list = preprocess_data(file_path, N_outputs=N_outputs)
    print(f"[INFO] create_dataset_from_file: {file_path} -> {len(data_list)} unique SMILES")

    dataset = []
    for smiles, mz_values, intensity_values, dependency_values in data_list:
        if len(mz_values) == 0:
            continue
        mol_features = compute_model_features(smiles)
        if mol_features is None:
            continue
        mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
        atoms = create_atoms(mol, atom_dict)
        bond_info = create_bond_dict(mol, bond_dict)
        fingerprints = create_fingerprints(radius, atoms, bond_info, fingerprint_dict, edge_dict, N_fingerprints=N_fingerprints)

        adjacency = Chem.GetAdjacencyMatrix(mol)
        adjacency = torch.FloatTensor(adjacency).to(device)
        fingerprints_tensor = torch.LongTensor(fingerprints).to(device)
        mz_tensor = torch.FloatTensor(mz_values).to(device)
        intensity_tensor = torch.FloatTensor([i / 1000.0 for i in intensity_values]).to(device)
        dependency_tensor = torch.FloatTensor(dependency_values).to(device)
        dense_target_tensor = build_dense_target(mz_values, intensity_values, device)
        molecular_sizes = torch.tensor([fingerprints_tensor.shape[0]], device=device)
        feature_tensor = torch.FloatTensor(mol_features).to(device)

        dataset.append((smiles, fingerprints_tensor, adjacency, molecular_sizes,
                         mz_tensor, intensity_tensor, dependency_tensor, feature_tensor,
                         dense_target_tensor))

    print(f"[INFO] create_dataset_from_file: {len(dataset)} valid tensor samples")
    return dataset, N_fingerprints


# ===== Saved-vocabulary loaders =====
def load_fingerprint_dict(path='output/checkpoint/fingerprint_dict.pth'):
    if os.path.exists(path):
        d = torch.load(path, map_location='cpu', weights_only=False)
        # Stored as a plain dict; return it unchanged.
        return dict(d)
    else:
        print(f"[WARN] fingerprint_dict not found at {path}. A new mapping will be created (NOT recommended for inference).")
        return None  # caller creates a fresh dict


def _load_dict_generic(path, label):
    """ Generic loader for atom_dict/bond_dict/edge_dict, mirroring
    load_fingerprint_dict(). Returns None (not an empty dict) when the file
    is missing, so callers can distinguish "no saved dict, fall back to a
    fresh one" from "loaded an empty dict". """
    if os.path.exists(path):
        d = torch.load(path, map_location='cpu', weights_only=False)
        return dict(d)
    print(f"[WARN] {label} not found at {path}. A fresh (per-call) mapping will be used, "
          f"which misaligns fingerprint_dict lookups relative to training; {label} is "
          f"written during training by create_datasets().")
    return None

