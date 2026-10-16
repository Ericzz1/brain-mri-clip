import numpy as np
import nibabel as nib
from scipy.ndimage import zoom


def load_nifti(path):
    nii = nib.load(path)
    nii = nib.as_closest_canonical(nii)
    data = nii.get_fdata(dtype=np.float32)
    if data.ndim == 4 and data.shape[-1] == 1:
        data = data[..., 0]
    if data.ndim != 3 or not np.isfinite(data).all():
        raise ValueError("Expected a finite 3D MRI volume (singleton fourth axis is allowed).")
    data = np.ascontiguousarray(data.transpose(2, 1, 0))
    spacing = nii.header.get_zooms()[:3][::-1]
    return data, spacing


def resample_spacing(img, spacing, target_spacing):
    if spacing is None or target_spacing is None:
        return img
    if np.allclose(spacing, target_spacing, atol=0.05):
        return img
    scale = np.array(spacing) / np.array(target_spacing)
    return zoom(img, scale, order=1)


def percentile_normalize(img, p_low=1, p_high=99, out_range=(-1.0, 1.0)):
    lo, hi = np.percentile(img, (p_low, p_high))
    img = np.clip(img, lo, hi)
    denom = (hi - lo) + 1e-8
    img = (img - lo) / denom
    a, b = out_range
    return img * (b - a) + a


def resize_to_shape(img, target_shape):
    if target_shape is None:
        return img
    if list(img.shape) == list(target_shape):
        return img
    scale = np.array(target_shape) / np.array(img.shape)
    return zoom(img, scale, order=1)


def crop_or_pad(img, target_shape, pad_value=-1.0):
    d, h, w = img.shape
    td, th, tw = target_shape
    out = img

    pd = max(0, td - d)
    ph = max(0, th - h)
    pw = max(0, tw - w)
    if pd > 0 or ph > 0 or pw > 0:
        out = np.pad(
            out,
            (
                (pd // 2, pd - pd // 2),
                (ph // 2, ph - ph // 2),
                (pw // 2, pw - pw // 2),
            ),
            mode='constant',
            constant_values=pad_value,
        )
        d, h, w = out.shape

    d0 = max(0, (d - td) // 2)
    h0 = max(0, (h - th) // 2)
    w0 = max(0, (w - tw) // 2)

    return out[d0:d0 + td, h0:h0 + th, w0:w0 + tw]


class DownstreamPreprocessor:
    def __init__(self, cfg):
        self.target_spacing = cfg['target_spacing']
        self.resize_shape = cfg.get('resize_shape', cfg.get('target_shape'))
        self.crop_shape = cfg.get('crop_shape', cfg.get('target_shape'))
        self.pad_value = -1.0
        self.normalize_cfg = cfg.get('normalize', {
            'p_low': 1, 'p_high': 99, 'out_range': [-1.0, 1.0]
        })

    def __call__(self, img, spacing):
        if img.ndim != 3:
            raise ValueError("Preprocessing expects a [D,H,W] volume.")

        img = resample_spacing(img, spacing, self.target_spacing)

        if self.resize_shape is not None:
            img = resize_to_shape(img, self.resize_shape)
        img = crop_or_pad(img, self.crop_shape, pad_value=self.pad_value)

        p_low = self.normalize_cfg.get('p_low', 1)
        p_high = self.normalize_cfg.get('p_high', 99)
        out_range = self.normalize_cfg.get('out_range', [-1.0, 1.0])
        img = percentile_normalize(img, p_low, p_high, out_range)

        return img.astype(np.float32)
