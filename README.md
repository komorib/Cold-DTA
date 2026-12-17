# DTAmodel

DTAmodel predicts protein-ligand binding affinity from a bound complex and
precomputed molecular and protein features. Pocket residues and ligand atoms
attend to full-chain ESM-2 and MSA Transformer representations. The model
projects a pooled MoLFormer embedding into one extra key/value token and
uses four geometry-aware attention blocks to predict affinity.

## Setup

Use Python 3.8 or later. Install the PyTorch build for your hardware and
then install the remaining dependencies from the repository root.

```bash
python -m pip install -r requirements.txt
python train.py --help
python inference.py --help
```

The reference environment used Python 3.8 and PyTorch 2.1. CUDA runs use
bfloat16 autocasting. Use `--device cpu` for float32 execution. Set
`--workers 0` to load features in the main process.

Both commands start from prepared features. Obtain the protein-ligand
structures, affinity labels and embeddings separately. You can use the
[portable layout](#portable-features) or the [DTA feature stores](#dta-feature-stores).
Inference requires a trained checkpoint. No weights or datasets are bundled.

## Train

Use distinct training and validation keys. The output directory must be new.

```bash
python train.py --manifest-root inputs --output runs/model --device cuda
```

Training reads `train_manifest.json` and `valid_manifest.json`. Affinities are
standardized with the training mean and population standard deviation.
The loss combines smooth L1 (beta 0.5), MSE (weight 0.15) and a pairwise
ranking term (weight 0.40, minimum normalized label gap 0.10).

The defaults are 30 epochs, seed 20261001, training batch size 16, validation
batch size 6, AdamW with learning rate and weight decay of 0.0001, 8% warmup,
cosine decay, gradient clipping at 1.0, and EMA decay of 0.995.

Training compares raw and EMA weights on validation data after each epoch.
It maximizes concordance first, then uses lower RMSE, lower MAE, higher
Pearson and higher stable-rank Spearman to break ties in that order.
`runs/model/best.pt` stores the selected weights, architecture settings and
normalization constants. `runs/model/history.jsonl` contains one log entry
per epoch. The trainer reloads the selected checkpoint and checks the
validation predictions before it exits.

## Predict

```bash
python inference.py --manifest-root inputs --split test \
  --checkpoint runs/model/best.pt --output predictions.csv --device cuda
```

The default batch size is 6. The command reads `test_manifest.json` and
writes a new CSV with columns `key,prediction` in manifest order. Predictions
are in the original training label units. The model receives no affinity
labels during prediction. Use `--split valid` for the validation manifest.

## Portable features

Create one UTF-8 JSON manifest per split. Each `file` path is relative to the
manifest directory. Keep sample identifiers unique within each split.
Training and validation require finite numeric `label` values. For example,
a training manifest can contain the following records.

```json
{
  "split": "train",
  "samples": [
    {"lmdb_key": "complex_a", "file": "features/a.npz", "label": 6.2},
    {"lmdb_key": "complex_b", "file": "features/b.npz", "label": 7.4}
  ]
}
```

Use the same format for `valid`. An unlabeled prediction manifest looks like this.

```json
{
  "split": "test",
  "samples": [
    {"lmdb_key": "complex_c", "file": "features/c.npz"}
  ]
}
```

Save each complex as a NumPy archive with `np.savez(path, **arrays)`. Use
numeric arrays without pickled objects or batch padding. Let P denote pocket
residues, A ligand atoms, E directed bonds and L residues across all chains.
Use a consistent residue and atom order throughout each complex.

| Array | Shape | Contents |
| --- | --- | --- |
| `fullchain_esm` | L x 640 | ESM-2 residue embeddings in chain order |
| `fullchain_msa` | L x 768 | MSA Transformer query embeddings in the same order |
| `molformer_molecule` | 768 | Pooled MoLFormer vector |
| `pocket_esm` | P x 640 | ESM-2 rows corresponding to pocket residues |
| `pocket_aa` | P | Integers 1 through 20 in ACDEFGHIKLMNPQRSTVWY order, 0 for unknown |
| `pocket_chain_index` | P | Zero-based integer chain indices |
| `pocket_sequence_position` | P | Zero-based integer positions within each chain |
| `pocket_coords` | P x 3 | Alpha-carbon coordinates in angstroms |
| `pocket_scalar` | P x 15 | Residue descriptors in the order below |
| `ligand_coords` | A x 3 | Atom coordinates in the protein coordinate frame |
| `ligand_categorical` | A x 19 | Atom descriptors in the order below |
| `ligand_continuous` | A x 2 | Atom logP contribution and partial charge |
| `bond_edges` | 2 x E | Zero-based integer source and target atom indices |
| `bond_features` | E x 6 | Directed bond descriptors in edge order |
| `residue_ligand_distance` | P x A | Minimum distance from any atom in each residue to each ligand atom, clipped to 0-32 angstroms |

For the LP-PDBBind representation, order chains by chain ID and use the
same ordering in both full-chain arrays. Select residues within 10 angstroms
of the ligand, taking at least the nearest 32 if available and at most 160.
Restore sequence order after pocket selection. Supply both directions of
each bond. Empty bond arrays have shapes `(2, 0)` and `(0, 6)`.

The descriptor columns follow the DTA feature order.

- **Residue descriptors** start with hydrophobicity, charge, polarity, aromaticity, hydrogen bond
  donor, acceptor, sine and cosine of phi, sine and cosine of psi, sine and
  cosine of omega, backbone completeness, side-chain completeness and
  beta-carbon validity.
- **Atom descriptors** start with atomic number, donor, acceptor, formal charge, hybridization,
  aromaticity, chiral tag, ring count, degree, total valence, hydrogen count,
  ring membership, minimum ring size, hydrophobic, polar, positive, negative,
  halogen and metal-binding candidate.
- **Bond descriptors** start with type, rotatable, aromatic, ring membership, conjugated and stereo.

## DTA feature stores

Existing DTA caches can be read directly. In this layout, omit `file` in
every sample, provide `lmdb_path` in the manifest for the full-chain ESM
store, and use the original `lmdb_key` values. The path may be relative to
the manifest. The reader expects the following prepared files.

```text
inputs/
  manifests/    train_manifest.json, valid_manifest.json, test_manifest.json
  complexes/    <split>/complexes.lmdb/
  msa/          source_manifest.json, targets.json
                aligned_msa/metadata.json
                aligned_msa/proteins.lmdb/
  molecules/    embeddings.npz
```

The molecule archive contains `keys` and finite `embeddings` with shape
N x 768. Deduplicated archives may use `unique_ids` with the key mapping
specified by `metadata.json` under `binding.inputs.path`. The LMDB readers
deserialize Python records, so only use trusted feature stores.

Set `MSA_SHA256` to the digest of the MSA encoder weights used to create
the selected feature store. The following commands use Bash.

```bash
features=(
  --manifest-root inputs/manifests
  --complex-root inputs/complexes
  --feature-cache inputs/msa
  --molecule-cache inputs/molecules
  --weight-sha256 "${MSA_SHA256:?Set the MSA encoder weight digest}"
)
python train.py "${features[@]}" --output runs/cached --device cuda
python inference.py "${features[@]}" --checkpoint runs/cached/best.pt \
  --split test --output cached_predictions.csv --device cuda
```

When the test split uses separate protein or molecule caches, point
`--feature-cache` and `--molecule-cache` at the corresponding test stores.

## License

MIT License

Copyright (c) 2025 GENTEL lab

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
