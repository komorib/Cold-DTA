"""DTAmodel for protein-ligand binding affinity prediction."""

import torch
from torch import nn

from dta.pocket import ComplexEncoder, PocketEncoder


MODEL_KWARGS = dict(
    model_width=512, layers=4, heads=8, dropout=0.20, latent_width=1024,
    msa_width=192, msa_layers=4, msa_heads=6, pair_factor=8, pair_width=96,
    interface_blocks=2, pair_token_width=256, pair_token_heads=8,
    pair_token_layers=2, pair_token_count=96,
)


class DTAmodel(ComplexEncoder):
    """Attend from pocket and ligand tokens to full-chain and molecule features."""

    def __init__(self, **kwargs):
        kwargs = {**MODEL_KWARGS, **kwargs}
        if kwargs["layers"] != 4:
            raise ValueError("DTAmodel requires four geometry blocks")
        # Construct eight blocks before retaining the first four. This preserves
        # the seeded initialization of projections created after the blocks.
        super().__init__(**{**kwargs, "layers": 8})
        width = int(kwargs["model_width"])
        heads = int(kwargs["heads"])
        self.full_esm_projection = nn.Sequential(nn.LayerNorm(640), nn.Linear(640, width))
        self.full_msa_projection = nn.Sequential(nn.LayerNorm(768), nn.Linear(768, width))
        self.full_fusion_norm = nn.LayerNorm(width)
        self.nonpocket_attention = nn.MultiheadAttention(
            width, heads, batch_first=True, dropout=float(kwargs["dropout"]),
        )
        self.nonpocket_norm = nn.LayerNorm(width)
        self.msa_pair_encoder = PocketEncoder(
            width=int(kwargs["msa_width"]),
            layers=int(kwargs["msa_layers"]),
            heads=int(kwargs["msa_heads"]),
            pair_factor=int(kwargs["pair_factor"]),
            pair_width=int(kwargs["pair_width"]),
            dropout=float(kwargs["dropout"]),
            interface_blocks=int(kwargs["interface_blocks"]),
            fullchain_width=640,
            input_key="pocket_esm",
        )
        self.fullchain_attention = self.nonpocket_attention
        del self.nonpocket_attention
        self.blocks = nn.ModuleList(list(self.blocks[:4]))
        self.freeze_fusion_head()
        with torch.random.fork_rng(devices=[]):
            self.early_projection = nn.Sequential(
                nn.LayerNorm(768), nn.Linear(768, width), nn.LayerNorm(width)
            )

    def _prepare_context_memory(self, source, full_mask, batch):
        value = batch.get("molformer_molecule")
        valid = (torch.is_tensor(value) and value.shape == (source.shape[0], 768)
                 and value.dtype == torch.float32 and value.device == source.device
                 and bool(torch.isfinite(value).all()))
        if not valid:
            raise ValueError("molformer_molecule must be finite FP32 [B,768]")
        token = self.early_projection(value).to(source.dtype)
        memory = torch.cat((source, token[:, None, :]), dim=1)
        token_mask = torch.ones((source.shape[0], 1), dtype=torch.bool,
                                device=full_mask.device)
        return memory, torch.cat((full_mask, token_mask), dim=1)

    def _tokens(self, batch, evolutionary):
        states, mask, token_types, gate = super()._tokens(batch, evolutionary)
        full_mask = batch.get("fullchain_mask")
        esm = batch.get("fullchain_esm")
        msa = batch.get("fullchain_msa")
        if (full_mask is None or esm is None or msa is None
                or full_mask.ndim != 2 or full_mask.dtype != torch.bool
                or esm.shape[:2] != full_mask.shape
                or msa.shape[:2] != full_mask.shape
                or esm.shape[-1] != 640 or msa.shape[-1] != 768
                or not bool(full_mask.any(dim=1).all())):
            raise ValueError("complete-chain ESM/MSA context is missing or misaligned")
        if not torch.isfinite(esm).all() or not torch.isfinite(msa).all():
            raise ValueError("complete-chain ESM/MSA context contains nonfinite values")
        source = self.full_fusion_norm(
            self.full_esm_projection(esm.float()) + self.full_msa_projection(msa.float())
        )
        source = source.masked_fill(~full_mask[..., None], 0.0)
        source, memory_mask = self._prepare_context_memory(source, full_mask, batch)
        context, _weights = self.fullchain_attention(
            states, source, source, key_padding_mask=~memory_mask,
            need_weights=False,
        )
        states = states + context * mask[..., None].to(context.dtype)
        return self.nonpocket_norm(states) * mask[..., None].to(states.dtype), mask, token_types, gate

    def forward(self, batch):
        if "fullchain_msa_pocket" in batch:
            raise ValueError("gathered pocket MSA is forbidden in the all-chain model")
        return super().forward(batch)
