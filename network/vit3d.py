import torch
from torch import nn
import torch.nn.functional as F

from einops import rearrange
from einops.layers.torch import Rearrange


def exists(val):
    return val is not None


def default(val, d):
    return val if exists(val) else d


def pair(val):
    ret = (val, val) if not isinstance(val, tuple) else val
    assert len(ret) == 2
    return ret


class ContinuousPositionBias(nn.Module):
    def __init__(self, *, dim, heads):
        """Learn a relative attention bias over the two in-plane axes."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, dim),  # 2D
            nn.LeakyReLU(0.1),
            nn.Linear(dim, dim),
            nn.LeakyReLU(0.1),
            nn.Linear(dim, heads),
        )
        self.register_buffer("rel_pos", None, persistent=False)

    def forward(self, *dimensions, device=None):
        device = device or next(self.parameters()).device

        if self.rel_pos is None or self.rel_pos.shape[1] != len(dimensions):
            positions = [torch.arange(d, device=device) for d in dimensions]
            grid = torch.stack(torch.meshgrid(*positions, indexing="ij"))
            grid = rearrange(grid, "c ... -> (...) c")
            rel_pos = rearrange(grid, "i c -> i 1 c") - rearrange(grid, "j c -> 1 j c")

            rel_pos = torch.sign(rel_pos) * torch.log(rel_pos.abs() + 1)

            self.register_buffer("rel_pos", rel_pos, persistent=False)

        # Compute coordinates before casting the bias network input to its weight dtype.
        target_dtype = self.net[0].weight.dtype

        rel_pos = self.net(self.rel_pos.to(target_dtype))

        return rearrange(rel_pos, "i j h -> h i j")


class TemporalPositionBias(nn.Module):
    """Relative bias across slice patches; 'temporal' denotes the depth axis."""

    def __init__(self, dim, heads):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, dim),
            nn.LeakyReLU(0.1),
            nn.Linear(dim, dim),
            nn.LeakyReLU(0.1),
            nn.Linear(dim, heads),
        )

    def forward(self, t, device=None):
        device = device or next(self.parameters()).device

        positions = torch.arange(t, device=device).float()

        rel_pos = positions.view(-1, 1) - positions.view(1, -1)

        rel_pos = torch.sign(rel_pos) * torch.log(rel_pos.abs() + 1)

        target_dtype = self.net[0].weight.dtype

        bias = self.net(rel_pos.unsqueeze(-1).to(target_dtype))

        return rearrange(bias, "i j h -> h i j")


class LayerNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.register_buffer("beta", torch.zeros(dim))

    def forward(self, x):
        return F.layer_norm(x, x.shape[-1:], self.gamma, self.beta)


class Attention(nn.Module):
    def __init__(self, dim, dim_head=64, heads=8, dropout=0.0):
        super().__init__()
        self.heads = heads

        inner_dim = dim_head * heads

        self.norm = LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Linear(inner_dim, dim, bias=False)
        self.dropout_p = dropout

    def forward(self, x, mask=None, attn_bias=None):
        b, n, _, h = *x.shape, self.heads

        x = self.norm(x)
        qkv = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = map(lambda t: rearrange(t, "b n (h d) -> b h n d", h=h), qkv)

        # Combine relative position bias and padding into one additive SDPA mask.

        merged_mask = None

        if attn_bias is not None:
            if q.dtype != attn_bias.dtype:
                attn_bias = attn_bias.to(q.dtype)
            merged_mask = attn_bias

        if mask is not None:
            # mask shape: [b, n] -> [b, 1, 1, n]
            mask_expanded = rearrange(mask, "b j -> b 1 1 j")
            mask_value = -torch.finfo(q.dtype).max

            if merged_mask is not None:
                merged_mask = merged_mask.masked_fill(~mask_expanded, mask_value)
            else:
                merged_mask = torch.zeros((b, 1, n, n), device=q.device, dtype=q.dtype)
                merged_mask = merged_mask.masked_fill(~mask_expanded, mask_value)

        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=merged_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,
        )

        out = rearrange(out, "b h n d -> b n (h d)")
        return self.to_out(out)


class FeedForward(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        inner_dim = int(dim * mult)

        self.net = nn.Sequential(
            LayerNorm(dim),
            nn.Linear(dim, inner_dim, bias=False),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inner_dim, dim, bias=False),
        )

    def forward(self, x):
        return self.net(x)


class Transformer(nn.Module):
    def __init__(
        self,
        dim,
        depth,
        dim_head=64,
        heads=8,
        ff_mult=4,
        attn_dropout=0.0,
        ff_dropout=0.0,
        peg=False,
        peg_causal=False,
    ):
        super().__init__()
        self.layers = nn.ModuleList([])

        for _ in range(depth):
            self.layers.append(
                nn.ModuleList(
                    [
                        Attention(
                            dim=dim,
                            dim_head=dim_head,
                            heads=heads,
                            dropout=attn_dropout,
                        ),
                        FeedForward(dim=dim, mult=ff_mult, dropout=ff_dropout),
                    ]
                )
            )

        self.norm_out = LayerNorm(dim)

    def forward(self, x, attn_bias=None, mask=None, video_shape=None):
        for attn, ff in self.layers:
            x = attn(x, mask=mask, attn_bias=attn_bias) + x
            x = ff(x) + x

        return self.norm_out(x)


class MRViT(nn.Module):
    def __init__(
        self,
        *,
        dim=384,
        codebook_size=4096,
        image_size=256,
        patch_size=32,
        temporal_patch_size=6,
        spatial_depth=3,
        temporal_depth=3,
        dim_head=48,
        heads=6,
        channels=1,
        modality_types=["T1", "T2", "FLAIR", "DWI", "T1_SAG", "T1_C"],
        modal_embedding_dim=64,
        checkpoint_grad=True,
    ):
        super().__init__()

        self.dim = dim
        self.image_size = pair(image_size)
        self.patch_size = pair(patch_size)
        self.temporal_patch_size = temporal_patch_size
        self.modality_types = modality_types
        self.num_modalities = len(modality_types)
        self.checkpoint_grad = checkpoint_grad

        self.modality_embeddings = nn.Parameter(
            torch.randn(self.num_modalities, modal_embedding_dim)
        )

        self.modality_conditioning = nn.Sequential(
            nn.Linear(modal_embedding_dim, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
            LayerNorm(dim),
        )

        patch_height, patch_width = self.patch_size

        self.to_patch_emb = nn.Sequential(
            nn.Conv3d(
                channels,
                dim,
                kernel_size=(temporal_patch_size, patch_height, patch_width),
                stride=(temporal_patch_size, patch_height, patch_width),
            ),
            Rearrange("b c t h w -> b t h w c"),
            nn.LayerNorm(dim),
        )

        self.spatial_rel_pos_bias = ContinuousPositionBias(dim=dim, heads=heads)

        self.temporal_rel_pos_bias = TemporalPositionBias(dim=dim, heads=heads)

        transformer_kwargs = dict(
            dim=dim, dim_head=dim_head, heads=heads, attn_dropout=0.1, ff_dropout=0.1
        )

        self.enc_spatial_transformer = Transformer(
            depth=spatial_depth, **transformer_kwargs
        )
        self.enc_temporal_transformer = Transformer(
            depth=temporal_depth, **transformer_kwargs
        )

        self.to_latent = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim))

        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    @property
    def patch_height_width(self):
        """Return the number of patches along each in-plane axis."""
        return (
            self.image_size[0] // self.patch_size[0],
            self.image_size[1] // self.patch_size[1],
        )

    def encode_modality(self, video, modality_idx, device=None):
        """Encode one MRI sequence in [B,C,D,H,W] order."""
        b = video.shape[0]

        if device is None:
            device = video.device

        if isinstance(self.to_patch_emb, nn.Sequential):
            target_dtype = self.to_patch_emb[0].weight.dtype
        else:
            target_dtype = next(self.parameters()).dtype

        if video.dtype != target_dtype:
            video = video.to(target_dtype)

        modality_emb = self.modality_embeddings[modality_idx]

        if video.ndim == 4:
            video = video.unsqueeze(2)

        tokens = self.to_patch_emb(video)  # [b, t, h, w, d]

        modality_cond = self.modality_conditioning(modality_emb)
        tokens = tokens + modality_cond.view(1, 1, 1, 1, -1)

        t, h, w = tokens.shape[1:4]
        video_shape = (b, t, h, w)

        tokens = rearrange(tokens, "b t h w d -> (b t) (h w) d")

        attn_bias = self.spatial_rel_pos_bias(h, w, device=device)

        if self.checkpoint_grad and self.training:
            tokens = torch.utils.checkpoint.checkpoint(
                self.enc_spatial_transformer,
                tokens,
                attn_bias,
                None,
                video_shape,
                use_reentrant=False,
            )
        else:
            tokens = self.enc_spatial_transformer(tokens, attn_bias=attn_bias)

        tokens = rearrange(tokens, "(b t) (h w) d -> b t h w d", b=b, h=h, w=w)

        tokens = rearrange(tokens, "b t h w d -> (b h w) t d")

        temporal_attn_bias = self.temporal_rel_pos_bias(
            t, device=device
        )  # [heads, t, t]

        if self.checkpoint_grad and self.training:
            tokens = torch.utils.checkpoint.checkpoint(
                self.enc_temporal_transformer,
                tokens,
                temporal_attn_bias,
                None,
                video_shape,
                use_reentrant=False,
            )
        else:
            tokens = self.enc_temporal_transformer(tokens, attn_bias=temporal_attn_bias)

        tokens = rearrange(tokens, "(b h w) t d -> b (t h w) d", b=b, h=h, w=w)

        global_features = tokens.mean(dim=1)
        latent = self.to_latent(global_features)

        return latent

    def forward(self, videos_dict, available_modalities):
        """Encode observed sequences and return masked-mean study features."""

        if isinstance(self.to_patch_emb, nn.Sequential):
            target_dtype = self.to_patch_emb[0].weight.dtype
            device = self.to_patch_emb[0].weight.device
        else:
            target_dtype = next(self.parameters()).dtype
            device = next(self.parameters()).device

        bs = len(available_modalities)

        all_features = torch.full(
            (bs, self.num_modalities, self.dim),
            fill_value=0.0,
            device=device,
            dtype=target_dtype,
        )

        modality_mask = torch.zeros(
            (bs, len(self.modality_types)), dtype=target_dtype, device=device
        )

        for i in range(bs):
            for j, mod in enumerate(self.modality_types):
                if mod in available_modalities[i]:
                    modality_mask[i, j] = 1.0
        if (modality_mask.sum(dim=1) == 0).any():
            raise ValueError(
                "Every sample must have at least one supported observed modality."
            )

        for mod_idx, mod_name in enumerate(self.modality_types):
            if modality_mask[:, mod_idx].sum() == 0:
                continue
            mod_name_upper = mod_name.upper()
            if mod_name_upper in videos_dict:
                observed = modality_mask[:, mod_idx].bool()
                video = videos_dict[mod_name_upper]
                if video.shape[0] == bs:
                    video = video[observed]
                elif video.shape[0] != int(observed.sum()):
                    raise ValueError(
                        "Modality tensor rows do not match the availability mask."
                    )
                features = self.encode_modality(video, mod_idx, device)

                features = features.to(all_features.dtype)

                all_features[:, mod_idx, :][modality_mask.bool()[:, mod_idx]] = features
            else:
                raise ValueError(
                    f"Advertised modality tensor is missing: {mod_name_upper}"
                )

        valid_mask = modality_mask.unsqueeze(-1).to(device)  # [B, num_modalities, 1]

        masked_features = all_features * valid_mask

        sum_features = masked_features.sum(dim=1)  # [B, feat_dim]
        valid_counts = valid_mask.sum(dim=1)  # [B, 1]

        valid_counts = torch.clamp(valid_counts, min=1e-8)
        fused_features = sum_features / valid_counts  # [B, feat_dim]

        return fused_features, all_features, modality_mask

