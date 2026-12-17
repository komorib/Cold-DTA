"""Read prepared DTA feature stores. Each worker opens its own LMDB handles."""

import json
from pathlib import Path
import pickle

import lmdb
import numpy as np

from .features import (
    ENCODER_NAME, WINDOW_POLICY, load_source_manifest, sha256_file, validate_feature_record,
)


def sequence_to_string(sequence_value):
    if isinstance(sequence_value, np.ndarray):
        return "".join(str(item) for item in sequence_value.reshape(-1).tolist())
    if isinstance(sequence_value, (list, tuple)):
        return "".join(str(item) for item in sequence_value)
    if isinstance(sequence_value, bytes):
        return sequence_value.decode("utf-8")
    return str(sequence_value)


def ordered_chain_items(protein_features):
    if isinstance(protein_features, dict):
        return [(key, protein_features[key]) for key in sorted(protein_features)]
    return [(str(index), chain) for index, chain in enumerate(protein_features)]


CANONICAL_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")


def normalize_query_sequence(value):
    sequence = "".join(sequence_to_string(value).split()).upper()
    if not sequence:
        raise ValueError("protein chain sequence is empty")
    return "".join(residue if residue in CANONICAL_AA else "X" for residue in sequence)


class MoleculeCache:
    """Load a cache with ``keys`` and FP32 ``embeddings`` arrays.

    Accepted files are ``embeddings.npz`` plus optional ``metadata.json``. The
    vectors must match the structural keys, directly or through the inventory.
    """

    def __init__(self, root):
        root = Path(root)
        with np.load(root / "embeddings.npz", allow_pickle=False) as data:
            ids = data["keys"].astype(str).tolist() if "keys" in data else data["unique_ids"].astype(str).tolist()
            vectors = np.asarray(data["embeddings"], dtype=np.float32)
        if vectors.shape != (len(ids), 768) or not np.isfinite(vectors).all():
            raise ValueError("molecule cache must contain finite FP32 [N,768]")
        if len(ids) != len(set(ids)):
            raise ValueError("molecule cache keys are duplicated")
        self.vectors = dict(zip(ids, vectors))
        self.key_to_id = {key: key for key in ids}
        metadata = root / "metadata.json"
        if metadata.exists():
            meta = json.loads(metadata.read_text())
            binding = meta.get("binding", {})
            inputs = binding.get("inputs", {}).get("path")
            if inputs:
                inventory_path = Path(inputs)
                if not inventory_path.is_absolute():
                    inventory_path = metadata.parent / inventory_path
                inventory = json.loads(inventory_path.read_text())["inventory"]
                self.key_to_id = {key: row["unique_id"] for key, row in inventory.items()}

    def get(self, key):
        unique_id = self.key_to_id.get(key, key)
        if unique_id not in self.vectors:
            raise KeyError("missing MoLFormer vector for %s" % key)
        return self.vectors[unique_id].copy()


class FeatureStore:
    def __init__(self, args, manifest, split, molecules):
        self.molecules = molecules
        self.complexes = args.complex_root / split / "complexes.lmdb"
        self.feature_cache = args.feature_cache / "aligned_msa"
        self.mode = "aligned_msa"
        self.weight_sha256 = args.weight_sha256
        source_manifest = args.source_manifest or args.feature_cache / "source_manifest.json"
        targets_path = args.targets or args.feature_cache / "targets.json"
        self.expected_sources = load_source_manifest(source_manifest)
        with Path(targets_path).open("r", encoding="utf-8") as handle:
            targets = json.load(handle)
        if not isinstance(targets, list):
            raise ValueError("sealed target inventory must be a list")
        self.queries = {str(row["sequence_id"]): str(row["query_sequence"]) for row in targets}
        if len(self.queries) != len(targets) or set(self.queries) != set(self.expected_sources):
            raise ValueError("target inventory differs from source manifest")
        with (self.feature_cache / "metadata.json").open("r", encoding="utf-8") as handle:
            metadata = json.load(handle)
        if (
            metadata.get("status") != "built"
            or metadata.get("encoder") != ENCODER_NAME
            or metadata.get("feature_mode") != self.mode
            or metadata.get("weights_sha256") != self.weight_sha256
            or metadata.get("source_manifest_sha256") != sha256_file(source_manifest)
            or metadata.get("window_policy") != WINDOW_POLICY
            or metadata.get("target_count") != len(targets)
        ):
            raise ValueError("full-chain cache metadata differs from the requested input")
        if not (self.feature_cache / "proteins.lmdb").is_dir():
            raise FileNotFoundError("full-chain feature LMDB is missing")
        source = Path(manifest["lmdb_path"]).expanduser()
        self.source_lmdb = (args.manifest_root / source).resolve()
        self._handles = {}

    def __getstate__(self):
        return dict(self.__dict__, _handles={})

    def close(self):
        for env in self._handles.values():
            env.close()
        self._handles.clear()

    def _environment(self, path):
        if path not in self._handles:
            self._handles[path] = lmdb.open(
                str(path), readonly=True, lock=False, readahead=False, meminit=False,
            )
        return self._handles[path]

    def read(self, key, label):
        with self._environment(self.complexes).begin() as transaction:
            raw = transaction.get(key.encode("utf-8"))
        if raw is None:
            raise KeyError("missing complex " + key)
        item = pickle.loads(bytes(raw))
        if item["key"] != key:
            raise ValueError("complex identifier mismatch for " + key)
        if label is not None:
            cached = float(item["label"])
            if not np.isfinite(cached) or abs(cached - label) > 1e-5:
                raise ValueError("complex label mismatch for " + key)
        item.pop("label", None)
        item.pop("pocket_msa", None)
        with self._environment(self.source_lmdb).begin(write=False) as transaction:
            raw = transaction.get(key.encode("utf-8"))
        if raw is None:
            raise KeyError("full-chain ESM source is missing for %s" % key)
        source = pickle.loads(bytes(raw))
        chains = list(ordered_chain_items(source["protein_features"]))
        profile_ids = tuple(str(value) for value in item["profile_ids"])
        if len(chains) != len(profile_ids):
            raise ValueError("source-chain count differs from structural cache")
        esm_parts, msa_parts, offsets, lengths = [], [], [], []
        cursor = 0
        with self._environment(self.feature_cache / "proteins.lmdb").begin(write=False) as transaction:
            for (_chain_name, chain), sid in zip(chains, profile_ids):
                query = normalize_query_sequence(chain["sequence"])
                if self.queries.get(sid) != query or sid not in self.expected_sources:
                    raise ValueError("full-chain ESM/MSA sequence identity differs")
                esm = np.asarray(chain["esm2_embedding"], dtype=np.float32)
                record_raw = transaction.get(sid.encode("ascii"))
                if record_raw is None:
                    raise KeyError("full-chain MSA feature is missing for %s" % sid)
                msa = validate_feature_record(
                    pickle.loads(bytes(record_raw)), sid, query, self.mode,
                    self.weight_sha256, self.expected_sources[sid],
                )
                if esm.shape != (len(query), 640) or msa.shape != (len(query), 768):
                    raise ValueError("complete-chain ESM/MSA shapes differ")
                if not np.isfinite(esm).all() or not np.isfinite(msa).all():
                    raise ValueError("complete-chain ESM/MSA contains nonfinite values")
                esm_parts.append(esm)
                msa_parts.append(np.asarray(msa, dtype=np.float32))
                offsets.append(cursor)
                lengths.append(len(query))
                cursor += len(query)
        chain_index = np.asarray(item["pocket_chain_index"], dtype=np.int64)
        position = np.asarray(item["pocket_sequence_position"], dtype=np.int64)
        if (chain_index.ndim != 1 or position.shape != chain_index.shape
                or np.any(chain_index < 0) or np.any(chain_index >= len(chains))):
            raise ValueError("pocket-to-full-chain mapping is malformed")
        chain_lengths = np.asarray(lengths, dtype=np.int64)
        if np.any(position < 0) or np.any(position >= chain_lengths[chain_index]):
            raise ValueError("pocket position exceeds complete-chain length")
        full_indices = np.asarray(offsets, dtype=np.int64)[chain_index] + position
        full_esm = np.concatenate(esm_parts, axis=0)
        full_msa = np.concatenate(msa_parts, axis=0)
        if not np.array_equal(
            np.asarray(item["pocket_esm"], dtype=np.float16),
            full_esm[full_indices].astype(np.float16),
        ):
            raise ValueError("structural pocket ESM is not aligned to the complete chain")
        item["fullchain_esm"] = full_esm
        item["fullchain_msa"] = full_msa
        item["molformer_molecule"] = self.molecules.get(key)
        return item
