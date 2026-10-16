# Preprocessing

## Pretraining Volumes

Volumes use in-plane spacing `1 x 1 mm` and through-plane spacing `5 mm`, with an output size of `256 x 256 x 32`. YAML spacing and shapes use `[D,H,W]` order.

1. Clip intensities at the 0.1 and 99.9 percentiles and normalize to `[-1,1]`.
2. Resample to `image.target_spacing: [5,1,1]` mm.
3. Center crop or pad to `image.target_shape: [32,256,256]`.

## Modalities

Training applies sequence-specific modality dropout, configured by `image.drop_modals` and `image.dropout_prob`. The supplied probabilities range from 0.1 to 0.6, with at least one available sequence retained.

The shared encoder uses learned modality embeddings. Study features are the masked mean of available modality-conditioned features; missing sequences are excluded.

## Visual Encoders

| Encoder | Default settings |
|---|---|
| ViT | In-plane patches `16 x 16`, slice depth `2`, four spatial and four through-plane transformer layers, eight attention heads |
| MedNeXt | 3D MedNeXt-L with GRN, residual blocks, and a 1,024-dimensional output |

For ViT, `temporal_patch_size` sets the slice depth. Image and text features are projected to 512 dimensions and L2-normalized.

## Downstream Volumes

ADNI and BraTS 2018 use a separate fixed preprocessing configuration for downstream feature extraction; it is distinct from the pretraining pipeline above. The downstream YAML files reproduce the configuration used for these transfer experiments:

1. Resample to `[1.5,1.5,1.5]` mm.
2. Resize to `[40,320,320]` and center crop to `[32,256,256]`.
3. Clip at the 1st and 99th percentiles and normalize to `[-1,1]`.

These settings are configurable in YAML. The same preprocessing is used for training, validation, and test feature extraction.
