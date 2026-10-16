import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint
from typing import List, Optional


def drop_path(x, drop_prob: float = 0.0, training: bool = False):
    """Drop paths (Stochastic Depth) per sample (when applied in main path of residual blocks)."""
    if drop_prob == 0.0 or not training:
        return x
    keep_prob = 1 - drop_prob
    shape = (x.shape[0],) + (1,) * (
        x.ndim - 1
    )  # work with diff dim tensors, not just 2D ConvNets
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()  # binarize
    output = x.div(keep_prob) * random_tensor
    return output


class LayerNorm(nn.Module):
    """LayerNorm that supports two data formats: channels_last (default) or channels_first."""

    def __init__(self, normalized_shape, eps=1e-5, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x, dummy_tensor=False):
        if self.data_format == "channels_last":
            return F.layer_norm(
                x, self.normalized_shape, self.weight, self.bias, self.eps
            )
        elif self.data_format == "channels_first":
            if x.ndim == 5:  # 3D: [B, C, D, H, W]
                x = x.permute(0, 2, 3, 4, 1)  # -> [B, D, H, W, C]
                x = F.layer_norm(
                    x, self.normalized_shape, self.weight, self.bias, self.eps
                )
                x = x.permute(0, 4, 1, 2, 3)  # -> [B, C, D, H, W]
            elif x.ndim == 4:  # 2D: [B, C, H, W]
                x = x.permute(0, 2, 3, 1)
                x = F.layer_norm(
                    x, self.normalized_shape, self.weight, self.bias, self.eps
                )
                x = x.permute(0, 3, 1, 2)
            return x

class MedNeXtBlock(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        exp_r: int = 4,
        kernel_size: int = 7,
        do_res: int = True,
        norm_type: str = "layer",
        n_groups: int = None,
        dim="3d",
        grn=False,
        drop_rate=0.0,
    ):
        super().__init__()

        self.do_res = do_res
        self.drop_rate = drop_rate

        assert dim in ["2d", "3d"]
        self.dim = dim
        conv = nn.Conv2d if dim == "2d" else nn.Conv3d

        # First convolution layer with DepthWise Convolutions
        self.conv1 = conv(
            in_channels=in_channels,
            out_channels=in_channels,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=in_channels if n_groups is None else n_groups,
        )

        # Normalization Layer.
        if norm_type == "group":
            self.norm = nn.GroupNorm(num_groups=in_channels, num_channels=in_channels)
        elif norm_type == "layer":
            self.norm = LayerNorm(
                normalized_shape=in_channels, data_format="channels_first"
            )

        # Second convolution (Expansion) layer with Conv 1x1x1
        self.conv2 = conv(
            in_channels=in_channels,
            out_channels=exp_r * in_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        # GeLU activations
        self.act = nn.GELU()

        # Third convolution (Compression) layer with Conv 1x1x1
        self.conv3 = conv(
            in_channels=exp_r * in_channels,
            out_channels=out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
        )

        self.grn = grn
        if grn:
            if dim == "3d":
                self.grn_beta = nn.Parameter(
                    torch.zeros(1, exp_r * in_channels, 1, 1, 1), requires_grad=True
                )
                self.grn_gamma = nn.Parameter(
                    torch.zeros(1, exp_r * in_channels, 1, 1, 1), requires_grad=True
                )
            elif dim == "2d":
                self.grn_beta = nn.Parameter(
                    torch.zeros(1, exp_r * in_channels, 1, 1), requires_grad=True
                )
                self.grn_gamma = nn.Parameter(
                    torch.zeros(1, exp_r * in_channels, 1, 1), requires_grad=True
                )

    def forward(self, x, training=False):
        x1 = x
        x1 = self.conv1(x1)
        x1 = self.act(self.conv2(self.norm(x1)))

        if self.grn:
            if self.dim == "3d":
                gx = torch.norm(x1, p=2, dim=(-3, -2, -1), keepdim=True)
            elif self.dim == "2d":
                gx = torch.norm(x1, p=2, dim=(-2, -1), keepdim=True)
            nx = gx / (gx.mean(dim=1, keepdim=True) + 1e-6)

            temp = x1 * nx

            temp.mul_(self.grn_gamma)
            temp.add_(self.grn_beta)

            x1 = x1 + temp

        x1 = self.conv3(x1)
        x1 = drop_path(x1, self.drop_rate, training)

        if self.do_res:
            x1.add_(x)
        return x1


class DownBlock(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size=2, dim="3d", norm_type="layer"
    ):
        super().__init__()

        conv = nn.Conv2d if dim == "2d" else nn.Conv3d

        self.conv1 = conv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=kernel_size,
            padding=0,
        )

        if norm_type == "group":
            self.norm = nn.GroupNorm(num_groups=in_channels, num_channels=in_channels)
        elif norm_type == "layer":
            self.norm = LayerNorm(
                normalized_shape=in_channels, data_format="channels_first"
            )

    def forward(self, x):
        return self.conv1(self.norm(x))


class UpBlock(nn.Module):
    def __init__(
        self, in_channels, out_channels, kernel_size=2, dim="3d", norm_type="layer"
    ):
        super().__init__()

        self.dim = dim
        conv = nn.ConvTranspose2d if dim == "2d" else nn.ConvTranspose3d

        self.conv1 = conv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=kernel_size,
            padding=0,
        )

        if norm_type == "group":
            self.norm = nn.GroupNorm(num_groups=in_channels, num_channels=in_channels)
        elif norm_type == "layer":
            self.norm = LayerNorm(
                normalized_shape=in_channels, data_format="channels_first"
            )

        self.act = nn.GELU()

    def forward(self, x):
        return self.act(self.conv1(self.norm(x)))


class InputBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_block,
        dim,
        do_res=False,
        grn=False,
        drop_rate=0.0,
        kernel_size=4,
        norm_type="layer",
    ):
        super().__init__()

        conv = nn.Conv2d if dim == "2d" else nn.Conv3d

        self.conv_in = conv(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            stride=kernel_size,
            padding=0,
        )

        self.norm = LayerNorm(
            normalized_shape=out_channels, data_format="channels_first"
        )

        self.conv_blocks = nn.ModuleList(
            [
                MedNeXtBlock(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    dim=dim,
                    do_res=do_res,
                    grn=grn,
                    drop_rate=drop_rate,
                    norm_type=norm_type,
                )
                for _ in range(num_block)
            ]
        )

    def forward(self, x, training=False):
        x1 = self.norm(self.conv_in(x))
        for block in self.conv_blocks:
            if training:
                x1 = checkpoint.checkpoint(block, x1, training, use_reentrant=False)
            else:
                x1 = block(x1, training)
        return x1


class EncoderBlock(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        num_block,
        dim,
        do_res,
        grn,
        drop_rate,
        kernel_size=2,
        norm_type="layer",
    ):
        super().__init__()

        self.down_sample = DownBlock(
            in_channels=in_channels,
            out_channels=out_channels,
            kernel_size=kernel_size,
            dim=dim,
            norm_type=norm_type,
        )

        self.conv_blocks = nn.ModuleList(
            [
                MedNeXtBlock(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    dim=dim,
                    do_res=do_res,
                    grn=grn,
                    drop_rate=drop_rate,
                    norm_type=norm_type,
                )
                for _ in range(num_block)
            ]
        )

    def forward(self, x, training=False):
        x = self.down_sample(x)
        for block in self.conv_blocks:
            x = block(x, training)
        return x


class MedNeXt(nn.Module):
    """Convolutional MRI encoder with modality conditioning and study-level pooling."""

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = 1000,
        model_id: str = "S",  # S, B, M, L
        dim: str = "3d",
        grn: bool = False,
        do_res: bool = True,
        checkpoint_grad: bool = True,
        checkpoint_style: str = None,
        stem_kernel_size: int = 2,
        norm_type: str = "layer",
        modality_types: Optional[List[str]] = None,
        modal_embedding_dim: int = 64,
        feature_dim: int = 1024,
    ):
        super().__init__()

        assert dim in ["2d", "3d"]
        self.dim = dim
        self.num_classes = num_classes
        self.do_res = do_res
        self.grn = grn
        self.checkpoint_grad = checkpoint_grad
        self.modality_types = modality_types or ["T1", "T2", "FLAIR", "DWI"]
        self.num_modalities = len(self.modality_types)
        self.feature_dim = feature_dim

        model_params = self._get_model_params(model_id)
        enc_kernel_sizes = model_params["enc_kernel_sizes"]
        enc_depths = model_params["enc_depths"]
        dims = model_params["dims"]
        drop_path_rate = model_params["drop_path_rate"]

        self.depths = enc_depths
        self.dims = dims

        if modality_types:
            self.modality_embeddings = nn.Parameter(
                torch.randn(self.num_modalities, modal_embedding_dim)
            )
            self.modality_conditioning = nn.Sequential(
                nn.Linear(modal_embedding_dim, dims[0]),
                nn.SiLU(),
                nn.Linear(dims[0], dims[0]),
                LayerNorm(dims[0], data_format="channels_last"),
            )

        # Stochastic depth
        dp_rates = [
            x.item() for x in torch.linspace(0, drop_path_rate, sum(enc_depths))
        ]

        # Input block
        self.input_block = InputBlock(
            in_channels=in_channels,
            out_channels=dims[0],
            num_block=enc_depths[0],
            dim=dim,
            do_res=do_res,
            grn=grn,
            drop_rate=dp_rates[0 : enc_depths[0]][0],
            kernel_size=stem_kernel_size,
            norm_type=norm_type,
        )

        # Encoder blocks
        self.encoder_blocks = nn.ModuleList()
        for i in range(len(enc_depths) - 1):
            stage = EncoderBlock(
                in_channels=dims[i],
                out_channels=dims[i + 1],
                num_block=enc_depths[i + 1],
                dim=dim,
                do_res=do_res,
                grn=grn,
                drop_rate=dp_rates[sum(enc_depths[: i + 1]) : sum(enc_depths[: i + 2])][
                    0
                ],
                kernel_size=enc_kernel_sizes[i],
                norm_type=norm_type,
            )
            self.encoder_blocks.append(stage)

        # Global average pooling
        if dim == "3d":
            self.avgpool = nn.AdaptiveAvgPool3d((1, 1, 1))
        else:
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        # Feature projection
        self.feature_proj = nn.Sequential(
            nn.Linear(dims[-1], feature_dim), nn.LayerNorm(feature_dim)
        )

        # Classification head
        self.head = (
            nn.Linear(feature_dim, num_classes) if num_classes > 0 else nn.Identity()
        )

        self.apply(self._init_weights)

    def _get_model_params(self, model_id):
        """Return block dimensions and depths for the requested model size."""
        if model_id == "S":  # Small
            return {
                "enc_kernel_sizes": [2, 2, 2, 2],
                "enc_depths": [2, 2, 8, 2],
                "dec_depths": [1, 1, 1, 1],
                "dims": [32, 64, 128, 256],
                "drop_path_rate": 0.0,
            }
        elif model_id == "B":  # Base
            return {
                "enc_kernel_sizes": [2, 2, 2, 2],
                "enc_depths": [2, 2, 8, 2],
                "dec_depths": [1, 1, 1, 1],
                "dims": [32, 64, 128, 256],
                "drop_path_rate": 0.1,
            }
        elif model_id == "M":  # Medium
            return {
                "enc_kernel_sizes": [2, 2, 2, 2],
                "enc_depths": [3, 4, 8, 3],
                "dec_depths": [1, 1, 1, 1],
                "dims": [64, 128, 256, 512],
                "drop_path_rate": 0.15,
            }
        elif model_id == "L":  # Large
            return {
                "enc_kernel_sizes": [2, 2, 2, 2],
                "enc_depths": [3, 4, 12, 3],
                "dec_depths": [1, 1, 1, 1],
                "dims": [96, 192, 384, 768],
                "drop_path_rate": 0.2,
            }
        else:
            raise ValueError(f"Unsupported model_id: {model_id}")

    def _init_weights(self, m):
        if isinstance(
            m, (nn.Conv2d, nn.Conv3d, nn.ConvTranspose2d, nn.ConvTranspose3d)
        ):
            nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)
        elif isinstance(m, (nn.GroupNorm, LayerNorm)):
            nn.init.constant_(m.weight, 1)
            nn.init.constant_(m.bias, 0)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_uniform_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def encode_modality(self, x, modality_idx=None):
        """Encode one MRI sequence with its modality embedding."""
        training = self.training
        target_dtype = self.input_block.conv_in.weight.dtype
        if x.dtype != target_dtype:
            x = x.to(target_dtype)

        if hasattr(self, "modality_embeddings") and modality_idx is not None:
            modality_emb = self.modality_embeddings[modality_idx]
            modality_cond = self.modality_conditioning(modality_emb)

        # Input block
        x = self.input_block(x, training)

        if hasattr(self, "modality_embeddings") and modality_idx is not None:
            if self.dim == "3d":
                x = x + modality_cond.view(1, -1, 1, 1, 1)
            else:
                x = x + modality_cond.view(1, -1, 1, 1)

        # Encoder blocks with Checkpoint Support
        for encoder_block in self.encoder_blocks:
            if self.checkpoint_grad and training:
                x = checkpoint.checkpoint(
                    encoder_block, x, training, use_reentrant=False
                )
            else:
                x = encoder_block(x, training)

        # Global pooling
        x = self.avgpool(x)  # [B, C, 1, 1, 1] or [B, C, 1, 1]
        x = torch.flatten(x, 1)  # [B, C]

        # Feature projection
        x = self.feature_proj(x)

        return x

    def forward(self, videos_dict, available_modalities=None):
        """Return individual sequence features and their masked study-level mean."""
        if isinstance(videos_dict, torch.Tensor):
            return self.encode_modality(videos_dict)

        model_dtype = self.input_block.conv_in.weight.dtype
        device = self.input_block.conv_in.weight.device

        batch_size = len(available_modalities) if available_modalities else 1

        all_features = torch.zeros(
            (batch_size, self.num_modalities, self.feature_dim),
            device=device,
            dtype=model_dtype,
        )
        modality_mask = torch.zeros(
            (batch_size, self.num_modalities), device=device, dtype=model_dtype
        )

        if available_modalities:
            for i in range(batch_size):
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
                mask_indices = modality_mask[:, mod_idx].bool()
                video = videos_dict[mod_name_upper]
                if video.shape[0] == batch_size:
                    video = video[mask_indices]
                elif video.shape[0] != int(mask_indices.sum()):
                    raise ValueError(
                        "Modality tensor rows do not match the availability mask."
                    )
                features = self.encode_modality(video, mod_idx)

                mask_indices = modality_mask[:, mod_idx].bool()
                all_features[mask_indices, mod_idx, :] = features.to(all_features.dtype)
            else:
                raise ValueError(
                    f"Advertised modality tensor is missing: {mod_name_upper}"
                )

        valid_mask = modality_mask.unsqueeze(-1)
        masked_features = all_features * valid_mask
        sum_features = masked_features.sum(dim=1)
        valid_counts = valid_mask.sum(dim=1)
        valid_counts = torch.clamp(valid_counts, min=1e-8)
        fused_features = sum_features / valid_counts

        return fused_features, all_features, modality_mask
