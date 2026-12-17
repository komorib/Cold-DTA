"""Check the provenance and alignment of cached MSA features."""

import hashlib
import json
from pathlib import Path

import numpy as np


WINDOW_POLICY = "aligned_columns_512_stride_256_right_aligned_tail_equal_mean_v1"
ENCODER_NAME = "esm_msa1b_t12_100M_UR50S"


def sha256_file(path, chunk_size=1 << 20):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value):
    return hashlib.sha256(str(value).encode("utf-8")).hexdigest()


FEATURE_WIDTH = 768
SOURCE_MANIFEST_VERSION = "fullchain_msa_sources_v1"
_FEATURE_MODES = ("query_only", "aligned_msa")


def _selector_identity(source):
    policy, digest = source.get("selector_policy"), source.get("selector_config_sha256")
    row_policy = source.get("row_validation_policy")
    if row_policy is not None and (row_policy != "first_valid_identifier_occurrence_v2"
                                   or policy is None or digest is None):
        raise ValueError("invalid row validation cache identity")
    if policy is None and digest is None:
        return {}
    if (policy not in ("query_then_first_valid_unique_homologs_v1", "query_then_diverse_maxmin_v1")
            or not isinstance(digest, str) or len(digest) != 64
            or any(char not in "0123456789abcdef" for char in digest)):
        raise ValueError("invalid selector cache identity")
    result = {"selector_policy": policy, "selector_config_sha256": digest}
    if row_policy is not None:
        result["row_validation_policy"] = row_policy
    return result


def _validate_source_entry(source):
    if not isinstance(source, dict):
        raise ValueError("full-chain source entry must be an object")
    for field in ("query_sha256", "a3m_sha256"):
        value = source.get(field)
        if not isinstance(value, str) or len(value) != 64 or any(
            character not in "0123456789abcdef" for character in value
        ):
            raise ValueError("full-chain source entry has invalid %s" % field)
    selections = source.get("selected_source_identifiers")
    if not isinstance(selections, dict) or set(selections) != set(_FEATURE_MODES):
        raise ValueError("full-chain source entry must specify both feature modes")
    maximum_depth = source.get("maximum_depth", 8)
    if type(maximum_depth) is not int or maximum_depth not in (8, 32):
        raise ValueError("unsupported sealed source maximum_depth")
    if maximum_depth == 32 and not _selector_identity(source):
        raise ValueError("depth-32 source requires an explicit sealed selection configuration")
    for mode in _FEATURE_MODES:
        identifiers = selections[mode]
        if (
            not isinstance(identifiers, list)
            or not 1 <= len(identifiers) <= maximum_depth
            or any(not isinstance(value, str) or not value for value in identifiers)
            or len(set(identifiers)) != len(identifiers)
        ):
            raise ValueError("full-chain source entry has invalid %s selection" % mode)
    if (
        len(selections["query_only"]) != 1
        or selections["aligned_msa"][0] != selections["query_only"][0]
    ):
        raise ValueError("full-chain source modes must share the query row")
    _selector_identity(source)
    return source


def load_source_manifest(path):
    """Load expected identities from this run's A3M inventory, not the feature cache."""

    with Path(path).expanduser().resolve().open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if not isinstance(manifest, dict) or manifest.get("version") != SOURCE_MANIFEST_VERSION:
        raise ValueError("full-chain source manifest version mismatch")
    sequences = manifest.get("sequences")
    if not isinstance(sequences, dict) or not sequences:
        raise ValueError("full-chain source manifest has no sequences")
    for sequence_id, source in sequences.items():
        if not isinstance(sequence_id, str) or not sequence_id:
            raise ValueError("full-chain source manifest has an invalid sequence ID")
        _validate_source_entry(source)
    return sequences


def _identity_fields(sequence_id, query_sha256, a3m_sha256, mode, weight_sha256, source_ids,
                     selector_identity=None):
    if mode not in ("query_only", "aligned_msa"):
        raise ValueError("unknown MSA feature mode")
    return {
        "encoder": ENCODER_NAME,
        "weights_sha256": str(weight_sha256),
        "feature_mode": mode,
        "sequence_id": str(sequence_id),
        "query_sha256": str(query_sha256),
        "a3m_sha256": str(a3m_sha256),
        "selected_source_identifiers": list(source_ids),
        "window_policy": WINDOW_POLICY,
        **(selector_identity or {}),
    }


def _identity_hash(fields):
    canonical = json.dumps(fields, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_feature_record(record, sequence_id, query_sequence, mode, weight_sha256, expected_source):
    """Require both internal integrity and the independently specified source."""

    _validate_source_entry(expected_source)
    expected_query_sha = sha256_text(query_sequence)
    if expected_source["query_sha256"] != expected_query_sha:
        raise ValueError("full-chain source query differs from the row cache")
    fields = _identity_fields(
        record.get("sequence_id"),
        record.get("query_sha256"),
        record.get("a3m_sha256"),
        record.get("feature_mode"),
        record.get("weights_sha256"),
        record.get("selected_source_identifiers", ()),
        _selector_identity(record),
    )
    if (
        fields["sequence_id"] != str(sequence_id)
        or fields["query_sha256"] != expected_query_sha
        or fields["feature_mode"] != mode
        or fields["weights_sha256"] != str(weight_sha256)
        or record.get("encoder") != ENCODER_NAME
        or record.get("window_policy") != WINDOW_POLICY
        or record.get("cache_identity_sha256") != _identity_hash(fields)
    ):
        raise ValueError("full-chain feature cache identity mismatch")
    if (
        fields["a3m_sha256"] != expected_source["a3m_sha256"]
        or fields["selected_source_identifiers"]
        != expected_source["selected_source_identifiers"][mode]
    ):
        raise ValueError("full-chain feature cache source mismatch")
    if _selector_identity(record) != _selector_identity(expected_source):
        raise ValueError("full-chain feature cache selector identity mismatch")
    values = np.asarray(record.get("embedding"))
    if values.shape != (len(query_sequence), FEATURE_WIDTH) or not np.isfinite(values).all():
        raise ValueError("full-chain feature cache has invalid shape or values")
    values = np.ascontiguousarray(values, dtype=np.float32)
    if record.get("embedding_sha256") != hashlib.sha256(values.tobytes()).hexdigest():
        raise ValueError("full-chain feature cache embedding hash mismatch")
    return values
