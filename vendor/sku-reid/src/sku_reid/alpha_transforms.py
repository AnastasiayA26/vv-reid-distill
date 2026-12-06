"""RGB + alpha input contract for the masked ReID encoder.

Channels 0:3 are ImageNet-normalized RGB times alpha. Channel 3 is the
true (possibly fractional) alpha [0,1]. This is NOT an estimated black mask.
"""
from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision.transforms import functional as TF
from .classifier_augment import SKUTrainTransform


def to_clean_rgba(image: Image.Image, *, require_alpha: bool = True) -> Image.Image:
    image = ImageOps.exif_transpose(image)
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    if require_alpha and not has_alpha:
        raise ValueError("Alpha-aware ReID requires a cutout with a real alpha channel (PNG/RGBA). "
                         "Do not use precomposited black RGB or guess alpha from black pixels. "
                         "Re-import original RGBA masks with --no-preprocess --alpha-background original.")
    rgba = image.convert('RGBA')
    data = np.array(rgba, copy=True)
    # Some RGBA files contain arbitrary colored RGB bytes behind alpha=0.
    # Removing those prevents interpolation/JPEG from smearing them into the object.
    data[data[:, :, 3] == 0, :3] = 0
    if not np.any(data[:, :, 3]):
        raise ValueError('The cutout alpha is completely transparent')
    return Image.fromarray(data, 'RGBA')


def letterbox_rgba(image: Image.Image, size: int, padding_px: int = 0) -> Image.Image:
    if padding_px < 0 or size <= padding_px * 2:
        raise ValueError('padding_px must be smaller than half the image size')
    inner = size - 2 * padding_px
    resized = ImageOps.contain(image, (inner, inner), method=Image.Resampling.BICUBIC)
    out = Image.new('RGBA', (size,size), (0,0,0,0))
    out.paste(resized, ((size - resized.width) // 2, (size - resized.height) // 2))
    return out


def pack_rgb_alpha(image: Image.Image, mean, std):
    alpha = TF.to_tensor(image.getchannel('A'))
    raw_rgb = TF.to_tensor(image.convert('RGB'))
    # Pixel values outside the visible mask never enter the backbone input.
    rgb = TF.normalize(raw_rgb, mean=mean, std=std) * alpha
    return torch.cat((rgb, alpha), dim=0)


class AlphaEvalTransform:
    def __init__(self, size, mean, std, preprocessing=None, require_alpha=True):
        self.size = int(size)
        self.mean, self.std = tuple(mean), tuple(std)
        self.preprocessing = preprocessing or {}
        self.require_alpha = require_alpha
        if self.preprocessing.get('mode', 'letterbox') != 'letterbox':
            raise ValueError('Alpha-aware ReID currently requires preprocessing.mode: letterbox')
        self.padding = int(self.preprocessing.get('padding_px', 0))

    def __call__(self, image):
        rgba = to_clean_rgba(image, require_alpha=self.require_alpha)
        return pack_rgb_alpha(letterbox_rgba(rgba, self.size, self.padding), self.mean, self.std)


class AlphaTrainTransform:
    def __init__(self, size, mean, std, augmentation=None, require_alpha=True):
        options = (augmentation or {}).get('classifier', augmentation or {})
        self.transform = SKUTrainTransform(size, mean, std, options, return_mask=True)
        self.require_alpha = require_alpha

    def __call__(self, image):
        return self.transform(to_clean_rgba(image, require_alpha=self.require_alpha))
