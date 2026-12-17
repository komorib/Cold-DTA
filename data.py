"""Read DTA feature arrays and pad variable-size complexes within a batch."""

import json
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset


def add_data_arguments(parser):
    parser.add_argument("--manifest-root", type=Path, required=True,
                        help="Directory containing <split>_manifest.json files")
    parser.add_argument("--complex-root", type=Path, help="Root of per-split complex LMDBs")
    parser.add_argument("--feature-cache", type=Path, help="MSA cache with aligned_msa/ inside")
    parser.add_argument("--source-manifest", type=Path, help="Override source_manifest.json")
    parser.add_argument("--targets", type=Path, help="Override targets.json")
    parser.add_argument("--weight-sha256", help="SHA-256 of the MSA encoder weights")
    parser.add_argument("--molecule-cache", type=Path, help="Folder containing embeddings.npz")
    parser.add_argument("--device", default="cuda", help="cpu, cuda or cuda:N")
    parser.add_argument("--workers", type=int, default=4)


class ComplexDataset(Dataset):
    def __init__(self, args, split, *, labeled, molecules=None):
        self.root = args.manifest_root
        path = self.root / (split + "_manifest.json")
        manifest = json.loads(path.read_text(encoding="utf-8"))
        if manifest["split"] != split:
            raise ValueError(f"expected split {split} in {path}")
        rows = manifest["samples"]
        self.keys = tuple(row["lmdb_key"] for row in rows)
        if not rows or len(set(self.keys)) != len(rows) or not all(
            isinstance(key, str) and key.strip() for key in self.keys
        ):
            raise ValueError(f"expected nonempty, unique sample keys in {path}")
        self.labels = None
        if labeled:
            self.labels = np.array([float(row["label"]) for row in rows], dtype=np.float64)
            if not np.isfinite(self.labels).all():
                raise ValueError(f"nonfinite labels in {path}")

        self.store = None
        if any("file" in row for row in rows):
            if not all(row.get("file") for row in rows):
                raise ValueError("each sample must have a file in portable mode")
            self.paths = [self.root / row["file"] for row in rows]
        else:
            if not all((args.complex_root, args.feature_cache, args.weight_sha256,
                        args.molecule_cache)):
                raise ValueError("LMDB inputs require --complex-root, --feature-cache, "
                                 "--weight-sha256 and --molecule-cache")
            from dta.cache import FeatureStore, MoleculeCache
            self.store = FeatureStore(args, manifest, split,
                                      molecules or MoleculeCache(args.molecule_cache))

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, index):
        key = self.keys[index]
        label = self.labels[index] if self.labels is not None else None
        if self.store is not None:
            arrays = self.store.read(key, label)
        else:
            with np.load(self.paths[index], allow_pickle=False) as source:
                arrays = {name: source[name] for name in FIELDS}
        sample = validate_features(key, arrays)
        sample["key"] = key
        if label is not None:
            sample["label"] = label
        return sample

    def close(self):
        if self.store is not None:
            self.store.close()


FIELDS = (
    "pocket_esm", "pocket_scalar", "pocket_aa", "pocket_coords",
    "pocket_chain_index", "pocket_sequence_position", "ligand_categorical",
    "ligand_continuous", "ligand_coords", "bond_edges", "bond_features",
    "residue_ligand_distance", "fullchain_esm", "fullchain_msa", "molformer_molecule",
)
INDEX_FIELDS = ("pocket_aa", "pocket_chain_index", "pocket_sequence_position", "bond_edges")


def validate_features(key, arrays):
    p = len(arrays["pocket_esm"])
    a = len(arrays["ligand_coords"])
    length = len(arrays["fullchain_esm"])
    e = len(arrays["bond_features"])
    if not 0 < p <= length or not a:
        raise ValueError(f"{key} has an invalid pocket, chain or ligand length")
    shapes = {
        "pocket_esm": (p, 640), "pocket_scalar": (p, 15), "pocket_aa": (p,),
        "pocket_coords": (p, 3), "pocket_chain_index": (p,),
        "pocket_sequence_position": (p,), "ligand_categorical": (a, 19),
        "ligand_continuous": (a, 2), "ligand_coords": (a, 3), "bond_edges": (2, e),
        "bond_features": (e, 6), "residue_ligand_distance": (p, a),
        "fullchain_esm": (length, 640), "fullchain_msa": (length, 768), "molformer_molecule": (768,),
    }
    sample = {}
    for field, shape in shapes.items():
        value = np.asarray(arrays[field])
        if value.shape != shape:
            raise ValueError(f"{key} {field} expected {shape}, received {value.shape}")
        if field in INDEX_FIELDS:
            if value.dtype.kind not in "iu" or np.any(value < 0):
                raise ValueError(f"{key} {field} requires nonnegative integer indices")
            value = value.astype(np.int64, copy=False)
        else:
            value = np.asarray(value, dtype=np.float32)
            if not np.isfinite(value).all():
                raise ValueError(f"{key} {field} contains nonfinite values")
        sample[field] = torch.from_numpy(value)
    if (torch.any(sample["bond_edges"] >= a) or torch.any(sample["pocket_aa"] > 20)
            or torch.any(sample["pocket_sequence_position"] >= length)):
        raise ValueError(f"index out of bounds for {key}")
    return sample


def collate(items):
    """Build dense geometry, attention masks and the full-chain context."""
    batch = {"keys": tuple(item["key"] for item in items)}
    if "label" in items[0]:
        batch["labels"] = torch.tensor([item["label"] for item in items], dtype=torch.float32)
    names = {"pocket_chain_index": "pocket_chain", "pocket_sequence_position": "pocket_position"}
    for field in FIELDS:
        if field in ("bond_edges", "bond_features", "residue_ligand_distance", "molformer_molecule"):
            continue
        batch[names.get(field, field)] = pad_sequence(
            [item[field] for item in items], batch_first=True,
            padding_value=-1 if field in names else 0,
        )
    for prefix, field in (("pocket", "pocket_esm"), ("ligand", "ligand_coords"),
                          ("fullchain", "fullchain_esm")):
        lengths = torch.tensor([len(item[field]) for item in items])
        batch[prefix + "_mask"] = torch.arange(batch[field].size(1))[None, :] < lengths[:, None]

    size, atoms = batch["ligand_mask"].shape
    residues = batch["pocket_mask"].size(1)
    distances = torch.full((size, residues, atoms), 32.0)
    bonds = torch.zeros((size, atoms, atoms, 7))
    for i, item in enumerate(items):
        distance = item["residue_ligand_distance"]
        p, a = distance.shape
        distances[i, :p, :a] = distance
        source, target = item["bond_edges"]
        bonds[i, source, target, 0] = 1
        bonds[i, source, target, 1:] = item["bond_features"]
    batch["residue_ligand_distance"] = distances
    batch["bond_features"] = bonds
    batch["contact_mask"] = batch["pocket_mask"][:, :, None] & batch["ligand_mask"][:, None, :]
    batch["molformer_molecule"] = torch.stack([item["molformer_molecule"] for item in items])
    return batch
