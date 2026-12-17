"""Residue-ligand interactions and distance-selected pair attention."""

from dataclasses import dataclass
import math

import torch
from torch import nn

from .geometry import MSAAxialBlock, GeometryBackbone, _masked_mean, _rbf


MSA_MASK_INDEX = 23
MSA_VOCABULARY_SIZE = 24
DISTOGRAM_BOUNDARIES = (4.0, 6.0, 8.0, 10.0, 12.0, 16.0, 20.0, 24.0, 32.0)
DISTOGRAM_BINS = len(DISTOGRAM_BOUNDARIES) + 1
INTERFACE_DISTANCE_BOUNDARIES = (3.0, 4.5, 6.0, 8.0, 10.0, 12.0, 16.0, 24.0)
INTERFACE_DISTANCE_BINS = len(INTERFACE_DISTANCE_BOUNDARIES) + 1
INTERFACE_RBF_BINS = 16


@dataclass(frozen=True)
class InterfaceFeatures:
    single: torch.Tensor
    pair: torch.Tensor
    pair_summary: torch.Tensor
    interface_pair: torch.Tensor
    interface_summary: torch.Tensor
    ligand_summary: torch.Tensor
    interface_distance_logits: torch.Tensor
    interface_contact_logits: torch.Tensor
    residue_contact_logits: torch.Tensor
    match_logits: torch.Tensor
    distogram_logits: torch.Tensor
    row_states: torch.Tensor


class InterfacePairBlock(nn.Module):
    def __init__(self, width, pair_width, distance_features, dropout):
        super().__init__()
        self.residue_norm = nn.LayerNorm(int(width))
        self.ligand_norm = nn.LayerNorm(int(width))
        self.residue_pair = nn.Linear(int(width), int(pair_width), bias=False)
        self.ligand_pair = nn.Linear(int(width), int(pair_width), bias=False)
        self.distance_pair = nn.Sequential(
            nn.Linear(int(distance_features), int(pair_width)),
            nn.SiLU(),
            nn.Linear(int(pair_width), int(pair_width)),
        )
        self.transition = nn.Sequential(
            nn.LayerNorm(int(pair_width)),
            nn.Linear(int(pair_width), 2 * int(pair_width)),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(2 * int(pair_width), int(pair_width)),
        )
        self.residue_update = nn.Linear(int(pair_width), int(width))
        self.ligand_update = nn.Linear(int(pair_width), int(width))
        self.residue_gate = nn.Sequential(nn.Linear(int(width), int(width)), nn.Sigmoid())
        self.ligand_gate = nn.Sequential(nn.Linear(int(width), int(width)), nn.Sigmoid())

    def forward(self, residue, ligand, distance_features, pair_mask,
                interface_message=None, relation_inputs=None):
        pair_mask_float = pair_mask[..., None].to(residue.dtype)
        pair = (
            self.residue_pair(self.residue_norm(residue))[:, :, None, :]
            + self.ligand_pair(self.ligand_norm(ligand))[:, None, :, :]
            + self.distance_pair(distance_features)
        )
        pair = pair + self.transition(pair)
        pair = pair * pair_mask_float
        if interface_message is not None:
            pair = pair + interface_message(pair, relation_inputs, pair_mask)
        residue_message = _masked_mean(pair, pair_mask, dimension=2)
        ligand_message = _masked_mean(pair, pair_mask, dimension=1)
        residue = residue + self.residue_gate(residue) * self.residue_update(residue_message)
        ligand = ligand + self.ligand_gate(ligand) * self.ligand_update(ligand_message)
        return residue, ligand, pair

class InterfaceLayers(nn.Module):
    def __init__(
        self,
        width=128,
        layers=4,
        heads=4,
        pair_factor=8,
        pair_width=64,
        dropout=0.10,
        interface_blocks=2,
    ):
        super().__init__()
        self.width = int(width)
        self.heads = int(heads)
        self.pair_factor = int(pair_factor)
        self.pair_width = int(pair_width)
        self.interface_block_count = int(interface_blocks)
        self.token_embedding = nn.Embedding(
            MSA_VOCABULARY_SIZE, self.width, padding_idx=22
        )
        self.insertion_embedding = nn.Sequential(nn.Linear(1, self.width), nn.SiLU())
        self.row_feature_embedding = nn.Sequential(
            nn.Linear(2, self.width), nn.SiLU(), nn.Linear(self.width, self.width)
        )
        self.query_row_embedding = nn.Parameter(torch.zeros(1, 1, 1, self.width))
        self.relative_position_bias = nn.Embedding(66, self.heads)
        self.blocks = nn.ModuleList(
            MSAAxialBlock(self.width, self.heads, dropout) for _ in range(int(layers))
        )
        self.final_norm = nn.LayerNorm(self.width)
        self.outer_left = nn.Linear(self.width, self.pair_factor)
        self.outer_right = nn.Linear(self.width, self.pair_factor)
        self.pair_projection = nn.Sequential(
            nn.LayerNorm(self.pair_factor * self.pair_factor),
            nn.Linear(self.pair_factor * self.pair_factor, 2 * self.pair_width),
            nn.SiLU(),
            nn.Dropout(float(dropout)),
            nn.Linear(2 * self.pair_width, self.pair_width),
        )
        self.pair_transition = nn.Sequential(
            nn.LayerNorm(self.pair_width),
            nn.Linear(self.pair_width, 2 * self.pair_width),
            nn.SiLU(),
            nn.Linear(2 * self.pair_width, self.pair_width),
        )
        self.residue_contact = nn.Linear(self.pair_width, 1)
        self.distogram_head = nn.Linear(self.pair_width, DISTOGRAM_BINS)
        self.atomic_number_embedding = nn.Embedding(128, self.width)
        self.ligand_adapter = nn.Sequential(
            nn.LayerNorm(20),
            nn.Linear(20, 2 * self.width),
            nn.SiLU(),
            nn.Linear(2 * self.width, self.width),
        )
        self.ligand_norm = nn.LayerNorm(self.width)
        self.bond_adapter = nn.Sequential(
            nn.Linear(7, self.width),
            nn.SiLU(),
            nn.Linear(self.width, self.width),
        )
        interface_centers = torch.linspace(0.0, 24.0, INTERFACE_RBF_BINS)
        self.register_buffer(
            "interface_distance_centers", interface_centers, persistent=True
        )
        self.interface_distance_width = float(
            interface_centers[1] - interface_centers[0]
        )
        self.interface_layers = nn.ModuleList(
            InterfacePairBlock(
                self.width,
                self.pair_width,
                INTERFACE_RBF_BINS + 1,
                dropout,
            )
            for _ in range(self.interface_block_count)
        )
        self.interface_distance_head = nn.Linear(
            self.pair_width, INTERFACE_DISTANCE_BINS
        )
        self.interface_contact_head = nn.Linear(self.pair_width, 1)
        self.match_residue = nn.Sequential(
            nn.LayerNorm(self.width), nn.Linear(self.width, self.pair_width)
        )
        self.match_ligand = nn.Sequential(
            nn.LayerNorm(self.width), nn.Linear(self.width, self.pair_width)
        )
        nn.init.normal_(self.query_row_embedding, std=0.02)


@dataclass(frozen=True)
class PairOutput:
    prediction: torch.Tensor
    latent: torch.Tensor
    contact_logits: torch.Tensor
    residue_contact_logits: torch.Tensor
    interface_distance_logits: torch.Tensor
    interface_contact_logits: torch.Tensor
    match_logits: torch.Tensor
    distogram_logits: torch.Tensor
    affinity_class_logits: torch.Tensor
    msa_gate: torch.Tensor


class InterfaceBackbone(GeometryBackbone):
    def __init__(
        self,
        model_width=384,
        layers=6,
        heads=8,
        dropout=0.10,
        latent_width=1024,
        distance_bins=32,
        msa_width=128,
        msa_layers=4,
        msa_heads=4,
        pair_factor=8,
        pair_width=64,
        interface_blocks=2,
    ):
        super().__init__(
            model_width=model_width,
            layers=layers,
            heads=heads,
            dropout=dropout,
            latent_width=latent_width,
            distance_bins=distance_bins,
            msa_width=msa_width,
            msa_layers=msa_layers,
            msa_heads=msa_heads,
            pair_factor=pair_factor,
            pair_width=pair_width,
        )
        self.msa_pair_encoder = InterfaceLayers(
            width=msa_width,
            layers=msa_layers,
            heads=msa_heads,
            pair_factor=pair_factor,
            pair_width=pair_width,
            dropout=dropout,
            interface_blocks=interface_blocks,
        )
        self.interface_residue_adapter = nn.Sequential(
            nn.LayerNorm(int(pair_width)), nn.Linear(int(pair_width), int(model_width))
        )
        self.interface_ligand_adapter = nn.Sequential(
            nn.LayerNorm(int(pair_width)), nn.Linear(int(pair_width), int(model_width))
        )
        self.interface_pair_bias = nn.Linear(int(pair_width), int(heads), bias=False)
        nn.init.zeros_(self.interface_residue_adapter[-1].weight)
        nn.init.zeros_(self.interface_residue_adapter[-1].bias)
        nn.init.zeros_(self.interface_ligand_adapter[-1].weight)
        nn.init.zeros_(self.interface_ligand_adapter[-1].bias)
        nn.init.zeros_(self.interface_pair_bias.weight)


    def _forward_with_evolutionary(self, batch, evolutionary):
        states, mask, token_types, gate = self._tokens(batch, evolutionary)
        pocket_count = batch["pocket_mask"].shape[1]
        states = torch.cat(
            (
                states[:, :1],
                states[:, 1 : 1 + pocket_count]
                + self.interface_residue_adapter(evolutionary.interface_summary),
                states[:, 1 + pocket_count :]
                + self.interface_ligand_adapter(evolutionary.ligand_summary),
            ),
            dim=1,
        )
        pair_bias = self._pair_bias(batch, token_types, evolutionary).clone()
        interface_bias = self.interface_pair_bias(
            evolutionary.interface_pair
        ).permute(0, 3, 1, 2)
        pair_bias[:, :, 1 : 1 + pocket_count, 1 + pocket_count :] += interface_bias
        pair_bias[:, :, 1 + pocket_count :, 1 : 1 + pocket_count] += (
            interface_bias.transpose(2, 3)
        )
        for block in self.blocks:
            states = block(states, pair_bias, mask)
        states = self.final_norm(states)
        pocket_count = batch["pocket_mask"].shape[1]
        global_state = states[:, 0]
        pocket_state = states[:, 1 : 1 + pocket_count]
        ligand_state = states[:, 1 + pocket_count :]
        pocket_pool = _masked_mean(pocket_state, batch["pocket_mask"], dimension=1)
        ligand_pool = _masked_mean(ligand_state, batch["ligand_mask"], dimension=1)
        latent = self.latent_head(
            torch.cat((global_state, pocket_pool, ligand_pool), dim=-1)
        )
        prediction = self.affinity_head(latent).squeeze(-1)
        affinity_class_logits = self.affinity_class_head(latent).squeeze(-1)
        contact_logits = torch.einsum(
            "bpd,bld->bpl",
            self.contact_residue(pocket_state),
            self.contact_ligand(ligand_state),
        ) / math.sqrt(128.0)
        contact_rbf = _rbf(
            batch["residue_ligand_distance"], self.distance_centers, self.distance_width
        )
        contact_logits = (
            contact_logits
            + self.contact_distance(contact_rbf).squeeze(-1)
            + evolutionary.interface_contact_logits
        )
        return PairOutput(
            prediction=prediction,
            latent=latent,
            contact_logits=contact_logits,
            residue_contact_logits=evolutionary.residue_contact_logits,
            distogram_logits=evolutionary.distogram_logits,
            interface_distance_logits=evolutionary.interface_distance_logits,
            interface_contact_logits=evolutionary.interface_contact_logits,
            match_logits=evolutionary.match_logits,
            affinity_class_logits=affinity_class_logits,
            msa_gate=gate,
        )


class ContactPairPool(nn.Module):
    """Geometry-ranked residue-ligand pair tokens with permutation-invariant pooling."""

    def __init__(self, pair_width, hidden_width, heads, layers, token_count, dropout):
        super().__init__()
        if int(hidden_width) % int(heads) != 0:
            raise ValueError("pair token hidden width must be divisible by heads")
        if int(token_count) <= 0:
            raise ValueError("pair token count must be positive")
        self.token_count = int(token_count)
        self.pair_projection = nn.Sequential(
            nn.LayerNorm(int(pair_width)),
            nn.Linear(int(pair_width), int(hidden_width)),
            nn.SiLU(),
            nn.Linear(int(hidden_width), int(hidden_width)),
        )
        centers = torch.linspace(0.0, 24.0, INTERFACE_RBF_BINS)
        self.register_buffer("distance_centers", centers, persistent=True)
        self.distance_width = float(centers[1] - centers[0])
        self.distance_projection = nn.Sequential(
            nn.Linear(INTERFACE_RBF_BINS + 1, int(hidden_width)),
            nn.SiLU(),
            nn.Linear(int(hidden_width), int(hidden_width)),
        )
        self.residue_embedding = nn.Embedding(MSA_VOCABULARY_SIZE, int(hidden_width))
        self.ligand_embedding = nn.Embedding(128, int(hidden_width))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=int(hidden_width),
            nhead=int(heads),
            dim_feedforward=4 * int(hidden_width),
            dropout=float(dropout),
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=int(layers)
        )
        self.score = nn.Sequential(
            nn.LayerNorm(int(hidden_width)),
            nn.Linear(int(hidden_width), int(hidden_width)),
            nn.SiLU(),
            nn.Linear(int(hidden_width), 1),
        )
        self.output = nn.Sequential(
            nn.LayerNorm(int(hidden_width)),
            nn.Linear(int(hidden_width), int(hidden_width)),
            nn.SiLU(),
        )


    @staticmethod
    def _gather(values, indices):
        return torch.gather(
            values, 1, indices[..., None].expand(-1, -1, values.shape[-1])
        )

    def forward(self, evolutionary, batch):
        pair = evolutionary.interface_pair
        batch_size, residue_count, ligand_count, pair_width = pair.shape
        valid = (
            batch["contact_mask"]
            & batch["pocket_mask"][:, :, None]
            & batch["ligand_mask"][:, None, :]
        )
        flat_distance = torch.where(
            valid,
            batch["residue_ligand_distance"],
            torch.full_like(batch["residue_ligand_distance"], float("inf")),
        ).reshape(batch_size, residue_count * ligand_count)
        token_count = min(self.token_count, residue_count * ligand_count)
        token_distance, flat_index = torch.topk(
            flat_distance, k=token_count, dim=1, largest=False, sorted=True
        )
        token_mask = torch.isfinite(token_distance)
        absent = ~token_mask.any(dim=1)
        if absent.any():
            token_mask = token_mask.clone()
            token_mask[absent, 0] = True
        flat_pair = pair.reshape(batch_size, residue_count * ligand_count, pair_width)
        pair_tokens = self._gather(flat_pair, flat_index)
        residue_index = torch.div(flat_index, ligand_count, rounding_mode="floor")
        ligand_index = torch.remainder(flat_index, ligand_count)
        query_tokens = batch["pocket_msa_tokens"][:, 0].clamp(0, MSA_MASK_INDEX)
        residue_tokens = torch.gather(query_tokens, 1, residue_index)
        atomic_numbers = batch["ligand_categorical"][..., 0].long().clamp(0, 127)
        ligand_tokens = torch.gather(atomic_numbers, 1, ligand_index)
        token_distance = token_distance.clamp(max=24.0)
        distance_rbf = _rbf(
            token_distance, self.distance_centers, self.distance_width
        )
        distance_features = torch.cat(
            (
                distance_rbf * token_mask[..., None].to(distance_rbf.dtype),
                token_mask[..., None].to(distance_rbf.dtype),
            ),
            dim=-1,
        )
        states = (
            self.pair_projection(pair_tokens)
            + self.distance_projection(distance_features)
            + self.residue_embedding(residue_tokens)
            + self.ligand_embedding(ligand_tokens)
        )
        states = states * token_mask[..., None].to(states.dtype)
        states = self.transformer(states, src_key_padding_mask=~token_mask)
        logits = self.score(states).squeeze(-1).masked_fill(~token_mask, -1.0e4)
        weights = torch.softmax(logits, dim=1)
        context = torch.sum(states * weights[..., None], dim=1)
        return self.output(context)


class PairReadout(InterfaceBackbone):
    """Multimodal encoder plus learned contact-aware pair-token readout."""

    def __init__(
        self,
        *args,
        pair_token_width=256,
        pair_token_heads=8,
        pair_token_layers=2,
        pair_token_count=96,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.pair_token_width = int(pair_token_width)
        self.pair_token_heads = int(pair_token_heads)
        self.pair_token_layers = int(pair_token_layers)
        self.pair_token_count = int(pair_token_count)
        self.pair_token_pool = ContactPairPool(
            pair_width=self.msa_pair_encoder.pair_width,
            hidden_width=self.pair_token_width,
            heads=self.pair_token_heads,
            layers=self.pair_token_layers,
            token_count=self.pair_token_count,
            dropout=kwargs.get("dropout", 0.10),
        )
        latent_width = int(self.affinity_head[0].in_features)
        self.pair_latent_head = nn.Sequential(
            nn.LayerNorm(self.pair_token_width),
            nn.Linear(self.pair_token_width, latent_width),
            nn.SiLU(),
            nn.Linear(latent_width, latent_width),
        )
        self.pair_affinity_head = nn.Sequential(
            nn.LayerNorm(latent_width),
            nn.Linear(latent_width, latent_width // 2),
            nn.SiLU(),
            nn.Dropout(kwargs.get("dropout", 0.10)),
            nn.Linear(latent_width // 2, 1),
        )
        nn.init.zeros_(self.pair_affinity_head[-1].weight)
        nn.init.zeros_(self.pair_affinity_head[-1].bias)

    def forward(self, batch):
        evolutionary = self.msa_pair_encoder(batch)
        base = self._forward_with_evolutionary(batch, evolutionary)
        pair_context = self.pair_token_pool(evolutionary, batch)
        pair_latent = self.pair_latent_head(pair_context)
        pair_residual = self.pair_affinity_head(pair_latent).squeeze(-1)
        return PairOutput(
            prediction=base.prediction + pair_residual,
            latent=torch.cat((base.latent, pair_latent), dim=-1),
            contact_logits=base.contact_logits,
            residue_contact_logits=base.residue_contact_logits,
            distogram_logits=base.distogram_logits,
            interface_distance_logits=base.interface_distance_logits,
            interface_contact_logits=base.interface_contact_logits,
            match_logits=base.match_logits,
            affinity_class_logits=base.affinity_class_logits,
            msa_gate=base.msa_gate,
        )
