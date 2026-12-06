"""Alpha-aware SKU augmentations. The segmentation mask is kept until final RGB matte.

Clean evaluation and inference remain unchanged. Robust validation applies a small,
fixed-per-image corruption, so epochs and dataloader worker counts are comparable.
"""
from __future__ import annotations

import hashlib
import io
import math
import random

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode


def _is_rgba(image: Image.Image) -> bool:
    """RGBA cutouts carry the visible-object mask independently from RGB color."""
    return image.mode == "RGBA"


def _apply_rgb(image: Image.Image, operation):
    """Apply a photometric operation to RGB while keeping alpha *exactly* unchanged.

    This prevents RGB-only operators (JPEG, exposure, noise, blur) from
    accidentally converting an invisible pixel into a visible one.
    """
    if not _is_rgba(image):
        return operation(image.convert("RGB"))
    alpha = image.getchannel("A")
    rgb = operation(image.convert("RGB"))
    rgb.putalpha(alpha)
    return rgb


def _black_composite(image: Image.Image) -> Image.Image:
    """Opaque black RGB for clean inference (no stochastic augmentations)."""
    if not _is_rgba(image):
        return image.convert("RGB")
    return Image.alpha_composite(
        Image.new("RGBA", image.size, (0, 0, 0, 255)), image
    ).convert("RGB")


def _final_black_matte(image: Image.Image, to_tensor, noise=None, impulse=None,
                       erase=None, *, rng=None, generator=None, return_mask=False):
    """Apply sensor noise to RGB first, then composite the original alpha on black.

    All pixels with alpha=0 remain EXACTLY black. Partially transparent pixels
    are correctly premultiplied (in floating point) after RGB corruptions.
    The padding/occlusion alpha mask is never modified by noise or JPEG.
    """
    rgba = image.convert("RGBA")
    alpha = to_tensor(rgba.getchannel("A"))
    tensor = to_tensor(rgba.convert("RGB"))
    if noise is not None:
        tensor = noise(tensor, rng=rng, generator=generator)
    if impulse is not None:
        tensor = impulse(tensor)
    if erase is not None:
        tensor = erase(tensor)
    if return_mask:
        return tensor, alpha
    return tensor * alpha


def letterbox(image: Image.Image, size: int, *, random_offset: float = 0.0):
    """Preserve aspect ratio and center/offset the image on an opaque black square."""
    mode = "RGBA" if _is_rgba(image) else "RGB"
    image = image.convert(mode)
    w, h = image.size
    if w < 1 or h < 1:
        raise ValueError("Empty source image")
    scale = size / max(w, h)
    resized = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.Resampling.BICUBIC)
    result = Image.new(mode, (size, size), (0, 0, 0, 0) if mode == "RGBA" else (0, 0, 0))
    free_x, free_y = size - resized.width, size - resized.height
    if random_offset:
        nx = max(0.0, min(1.0, 0.5 + random.uniform(-random_offset, random_offset)))
        ny = max(0.0, min(1.0, 0.5 + random.uniform(-random_offset, random_offset)))
    else:
        nx = ny = 0.5
    result.paste(resized, (round(free_x * nx), round(free_y * ny)))
    return result


def add_black_padding(image: Image.Image, pad_px: int) -> Image.Image:
    """Inset a letterboxed square by `pad_px` on every side, retaining output size.

    Padding is measured in FINAL model-input pixels (e.g. 0..16 at 224px), not
    original cutout pixels. Keeping the output dimensions avoids model changes.
    """
    if pad_px < 0:
        raise ValueError("pad_px must be nonnegative")
    if pad_px == 0:
        return image
    width, height = image.size
    if pad_px * 2 >= min(width, height):
        raise ValueError("padding must be smaller than half the input size")
    inner = image.resize((width - 2 * pad_px, height - 2 * pad_px), Image.Resampling.BICUBIC)
    rgba = _is_rgba(image)
    result = Image.new("RGBA" if rgba else "RGB", image.size,
                       (0, 0, 0, 0) if rgba else (0, 0, 0))
    result.paste(inner, (pad_px, pad_px))
    return result


def _padding_pixels(cfg, size, rng=None):
    rng = rng or random
    minimum = int(cfg.get("padding_min_px", 0))
    maximum = int(cfg.get("padding_max_px", 16))
    if minimum < 0 or maximum < minimum or maximum * 2 >= size:
        raise ValueError("Expected 0 <= padding_min_px <= padding_max_px < image_size / 2")
    return rng.randint(minimum, maximum)


def edge_crop(image, probability=0.55, fraction=0.22, *, rng=None):
    """Crop top OR bottom, and/or left OR right, without removing the full object."""
    rng = rng or random
    w, h = image.size
    left = top = 0
    right, bottom = w, h
    if rng.random() < probability:
        amt = min(h - 1, round(rng.uniform(min(0.04, fraction), fraction) * h))
        if rng.choice((True, False)):
            top += amt
        else:
            bottom -= amt
    if rng.random() < probability:
        amt = min(w - 1, round(rng.uniform(min(0.04, fraction), fraction) * w))
        if rng.choice((True, False)):
            left += amt
        else:
            right -= amt
    return image.crop((left, top, right, bottom))


def edge_occlude(image, probability=0.2, fraction=0.14):
    """Black out entire strips from random edges to emulate imperfect segmentation."""
    if random.random() >= probability:
        return image
    image = image.copy()
    w, h = image.size
    draw = ImageDraw.Draw(image)
    fill = (0, 0, 0, 0) if _is_rgba(image) else (0, 0, 0)
    if random.random() < 0.75:
        amt = max(1, round(h * random.uniform(0.03, fraction)))
        if random.choice((True, False)):
            draw.rectangle((0, 0, w, amt - 1), fill=fill)
        else:
            draw.rectangle((0, h - amt, w, h), fill=fill)
    if random.random() < 0.75:
        amt = max(1, round(w * random.uniform(0.03, fraction)))
        if random.choice((True, False)):
            draw.rectangle((0, 0, amt - 1, h), fill=fill)
        else:
            draw.rectangle((w - amt, 0, w, h), fill=fill)
    return image


class PartialVisibilityOcclusion:
    """Hide part of the existing cutout WITHOUT cropping/zooming the remainder.

    This is a segmentation-like black mask: preserves the visible object's original
    scale and position. Only one boundary is masked per call, so the occluded
    fraction is predictable. Intended for products hidden behind another object.
    """
    def __init__(self, probability=0.0, fraction=(0.25, 0.50),
                 severe_p=0.0, severe_fraction=(0.50, 0.65)):
        self.probability = float(probability)
        self.fraction = tuple(map(float, fraction))
        self.severe_p = float(severe_p)
        self.severe_fraction = tuple(map(float, severe_fraction))
        if not 0 <= self.probability <= 1 or not 0 <= self.severe_p <= 1:
            raise ValueError("Occlusion probabilities must be in [0,1]")
        for bounds in (self.fraction, self.severe_fraction):
            if len(bounds) != 2 or not (0 <= bounds[0] <= bounds[1] < 1):
                raise ValueError("Occlusion fractions must satisfy 0 <= min <= max < 1")

    def __call__(self, image: Image.Image, *, rng=None, force=False):
        rng = rng or random
        if not force and rng.random() >= self.probability:
            return image
        bounds = self.severe_fraction if rng.random() < self.severe_p else self.fraction
        fraction = rng.uniform(*bounds)
        side = rng.randrange(4)
        w, h = image.size
        # RGBA path uses the TRUE instance mask, not darkness of the label.
        # Fallback RGB behavior is preserved for older direct callers.
        x0, y0, x1, y1 = _foreground_bounds(image)
        product_width = x1 - x0
        product_height = y1 - y0
        output = image.copy()
        painter = ImageDraw.Draw(output)
        fill = (0, 0, 0, 0) if _is_rgba(output) else (0, 0, 0)
        if side == 0:  # left
            amount = min(product_width - 1, max(1, round(product_width * fraction)))
            painter.rectangle((0, 0, x0 + amount - 1, h - 1), fill=fill)
        elif side == 1:  # right
            amount = min(product_width - 1, max(1, round(product_width * fraction)))
            painter.rectangle((x1 - amount, 0, w - 1, h - 1), fill=fill)
        elif side == 2:  # top
            amount = min(product_height - 1, max(1, round(product_height * fraction)))
            painter.rectangle((0, 0, w - 1, y0 + amount - 1), fill=fill)
        else:  # bottom
            amount = min(product_height - 1, max(1, round(product_height * fraction)))
            painter.rectangle((0, y1 - amount, w - 1, h - 1), fill=fill)
        return output



def _foreground_bounds(image: Image.Image):
    """Approximate product extent in an RGB cutout composited onto black."""
    if _is_rgba(image):
        mask = np.asarray(image.getchannel("A")) > 0
    else:
        arr = np.asarray(image.convert("RGB"))
        mask = arr.max(axis=2) > 3
    if mask.any():
        ys, xs = np.nonzero(mask)
        return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)
    return (0, 0, image.width, image.height)


class PartialVisibilityCrop:
    """Produce a tight cutout containing only a visible portion of the product.

    Unlike PartialVisibilityOcclusion, this actually crops the input *before*
    letterboxing. The remaining fragment will therefore be recentered/resized,
    as happens with a segmentation crop whose bounding box was clipped.
    Cuts only one side per image, measured against the product foreground rather
    than against the black border, so a 50% cut represents half the object span.
    """
    def __init__(self, probability=0.0, fraction=(0.2, 0.48),
                 severe_p=0.0, severe_fraction=(0.48, 0.63)):
        self.probability = float(probability)
        self.fraction = tuple(map(float, fraction))
        self.severe_p = float(severe_p)
        self.severe_fraction = tuple(map(float, severe_fraction))
        if not 0 <= self.probability <= 1 or not 0 <= self.severe_p <= 1:
            raise ValueError("Crop probabilities must be in [0,1]")
        for bounds in (self.fraction, self.severe_fraction):
            if len(bounds) != 2 or not (0 <= bounds[0] <= bounds[1] < 1):
                raise ValueError("Crop fractions must satisfy 0 <= min <= max < 1")

    def __call__(self, image: Image.Image, *, rng=None, force=False):
        rng = rng or random
        if not force and rng.random() >= self.probability:
            return image
        bounds = self.severe_fraction if rng.random() < self.severe_p else self.fraction
        fraction = rng.uniform(*bounds)
        x0, y0, x1, y1 = _foreground_bounds(image)
        width, height = x1 - x0, y1 - y0
        side = rng.randrange(4)
        if side < 2 and width <= 1 or side >= 2 and height <= 1:
            return image
        if side == 0:  # crop from left
            x0 += min(width - 1, max(1, round(width * fraction)))
        elif side == 1:  # crop from right
            x1 -= min(width - 1, max(1, round(width * fraction)))
        elif side == 2:  # crop from top
            y0 += min(height - 1, max(1, round(height * fraction)))
        else:  # crop from bottom
            y1 -= min(height - 1, max(1, round(height * fraction)))
        return image.crop((x0, y0, x1, y1))


def choose_partial_visibility(image, crop, occlusion, *, rng=None):
    """Mutually exclusive partial cropping / black masking / intact image.

    The probabilities are unconditional. No sample receives both severe forms;
    other edge cutting should likewise be skipped if a partial variant is used.
    """
    rng = rng or random
    if crop.probability + occlusion.probability > 1 + 1e-9:
        raise ValueError("partial_crop_p + partial_occlusion_p must be <= 1")
    draw = rng.random()
    if draw < crop.probability:
        return crop(image, rng=rng, force=True), "crop"
    if draw < crop.probability + occlusion.probability:
        return occlusion(image, rng=rng, force=True), "mask"
    return image, None


class LowResolutionDegradation:
    """Severe downscale -> upscale, with optional second resampling pass.

    Target min-side resolution is sampled logarithmically, so 8px and 80px are
    both explored. Upsample filter switches between nearest, bilinear and bicubic
    to mimic different camera and segmentation resize pipelines.
    """
    def __init__(self, probability=0.75, min_side_px=8, max_side_px=96,
                 double_pass_p=0.25):
        self.probability = float(probability)
        self.min_side_px = int(min_side_px)
        self.max_side_px = int(max_side_px)
        self.double_pass_p = float(double_pass_p)
        if self.min_side_px < 1 or self.max_side_px < self.min_side_px:
            raise ValueError("lowres_min_side_px must be >=1 and <= lowres_max_side_px")

    def __call__(self, image, *, rng=None):
        rng = rng or random
        if rng.random() >= self.probability:
            return image
        w, h = image.size
        target = math.exp(rng.uniform(math.log(self.min_side_px), math.log(self.max_side_px)))
        factor = min(1.0, target / min(w, h))
        small_size = (max(1, round(w * factor)), max(1, round(h * factor)))
        down_filter = rng.choice((Image.Resampling.BOX, Image.Resampling.BILINEAR, Image.Resampling.BICUBIC))
        up_filter = rng.choice((Image.Resampling.NEAREST, Image.Resampling.BILINEAR, Image.Resampling.BICUBIC))
        result = image.resize(small_size, down_filter)
        if rng.random() < self.double_pass_p and min(result.size) > 4:
            second = rng.uniform(0.40, 0.85)
            result = result.resize((max(2, round(result.width * second)),
                                    max(2, round(result.height * second))),
                                   rng.choice((Image.Resampling.BOX, Image.Resampling.BILINEAR)))
        return result.resize((w, h), up_filter)


class LuminanceExposure:
    """Modify luminance without independently jittering hue or saturation.

    With the default shadow_style='directional' this behaves like the legacy
    smooth directional ramp. Opt-in 'mixed' draws soft angled cast-shadow
    edges, wide shadow bands and localized spots, resembling uneven shelves.
    No SKU pixels are replaced or pasted from other products.
    """

    def __init__(self, probability=0.0, exposure=(0.45, 1.08), gamma=(0.9, 1.35),
                 shadow_p=0.0, shadow_strength=(0.15, 0.45), *,
                 shadow_style='directional', shadow_count=(1, 1),
                 shadow_softness=(0.05, 0.20), shadow_width=(0.18, 0.48),
                 highlight_p=0.0, highlight_strength=(0.05, 0.16)):
        self.probability = float(probability)
        self.exposure = tuple(map(float, exposure))
        self.gamma = tuple(map(float, gamma))
        self.shadow_p = float(shadow_p)
        self.shadow_strength = tuple(map(float, shadow_strength))
        self.shadow_style = str(shadow_style)
        self.shadow_count = tuple(map(int, shadow_count))
        self.shadow_softness = tuple(map(float, shadow_softness))
        self.shadow_width = tuple(map(float, shadow_width))
        self.highlight_p = float(highlight_p)
        self.highlight_strength = tuple(map(float, highlight_strength))
        if not all(0 <= p <= 1 for p in (self.probability, self.shadow_p, self.highlight_p)):
            raise ValueError('Lighting probabilities must be in [0,1]')
        for name, pair in (
            ('lowlight_exposure', self.exposure), ('lowlight_gamma', self.gamma),
            ('lowlight_shadow_strength', self.shadow_strength),
            ('lowlight_shadow_softness', self.shadow_softness),
            ('lowlight_shadow_width', self.shadow_width),
            ('lowlight_highlight_strength', self.highlight_strength),
        ):
            if len(pair) != 2 or not 0 < pair[0] <= pair[1]:
                raise ValueError(f'{name} must have 0 < min <= max')
        if self.shadow_strength[1] >= 1:
            raise ValueError('lowlight_shadow_strength must be < 1')
        if self.shadow_style not in ('directional', 'cast', 'band', 'spot', 'mixed'):
            raise ValueError('lowlight_shadow_style must be directional/cast/band/spot/mixed')
        if len(self.shadow_count) != 2 or not 1 <= self.shadow_count[0] <= self.shadow_count[1] <= 4:
            raise ValueError('lowlight_shadow_count must contain two integers from 1 to 4')

    @staticmethod
    def _smoothstep(value):
        value = np.clip(value, 0.0, 1.0)
        return value * value * (3.0 - 2.0 * value)

    def _shadow(self, xx, yy, rng, style):
        strength = rng.uniform(*self.shadow_strength)
        angle = rng.uniform(0.0, 2.0 * math.pi)
        center_x, center_y = rng.uniform(0.05, 0.95), rng.uniform(0.05, 0.95)
        distance = (xx - center_x) * math.cos(angle) + (yy - center_y) * math.sin(angle)
        softness = rng.uniform(*self.shadow_softness)
        if style == 'directional':
            direction = rng.randrange(4)
            ramp = (xx if direction == 0 else 1.0 - xx if direction == 1
                    else yy if direction == 2 else 1.0 - yy)
            field = ramp
        elif style == 'cast':
            # Soft angled boundary shading one side of a package/shelf.
            field = self._smoothstep((distance + softness) / (2.0 * softness))
        elif style == 'band':
            # Wide strip with two diffuse edges (shadow from a nearby shelf).
            half_width = 0.5 * rng.uniform(*self.shadow_width)
            field = self._smoothstep((half_width + softness - np.abs(distance)) / softness)
        else:  # spot
            radius_x = rng.uniform(*self.shadow_width)
            radius_y = rng.uniform(*self.shadow_width)
            field = np.exp(-0.5 * (((xx - center_x) / radius_x) ** 2 +
                                    ((yy - center_y) / radius_y) ** 2))
        return (1.0 - strength * field).astype(np.float32)

    def __call__(self, image: Image.Image, *, rng=None):
        rng = rng or random
        if rng.random() >= self.probability:
            return image
        gain = rng.uniform(*self.exposure)
        gamma = rng.uniform(*self.gamma)
        alpha = image.getchannel("A") if _is_rgba(image) else None
        hsv = image.convert('RGB').convert('HSV')
        hue, saturation, value = hsv.split()
        arr = np.asarray(value, dtype=np.float32) / 255.0
        arr = np.power(arr, gamma) * gain
        if rng.random() < self.shadow_p:
            yy, xx = np.mgrid[0:image.height, 0:image.width].astype(np.float32)
            xx /= max(1, image.width - 1)
            yy /= max(1, image.height - 1)
            count = rng.randint(*self.shadow_count)
            shading = np.ones_like(arr)
            for _ in range(count):
                style = rng.choice(('directional', 'cast', 'band', 'spot')) \
                    if self.shadow_style == 'mixed' else self.shadow_style
                shading *= self._shadow(xx, yy, rng, style)
            # Protect identifying marks from being made completely black.
            arr *= np.maximum(shading, 0.23)
        if rng.random() < self.highlight_p:
            yy, xx = np.mgrid[0:image.height, 0:image.width].astype(np.float32)
            xx /= max(1, image.width - 1)
            yy /= max(1, image.height - 1)
            cx, cy = rng.uniform(0.1, 0.9), rng.uniform(0.1, 0.9)
            radius = rng.uniform(0.20, 0.48)
            spot = np.exp(-0.5 * (((xx - cx) / radius) ** 2 +
                                  ((yy - cy) / radius) ** 2))
            arr *= 1.0 + rng.uniform(*self.highlight_strength) * spot
        value_out = Image.fromarray(np.clip(arr * 255.0 + 0.5, 0, 255).astype(np.uint8))
        output = Image.merge('HSV', (hue, saturation, value_out)).convert('RGB')
        if alpha is not None:
            output.putalpha(alpha)
        return output


class JPEGCompression:
    def __init__(self, probability: float = 0.15, min_quality: int = 40):
        self.probability = probability
        self.min_quality = min_quality

    def __call__(self, image, *, rng=None):
        rng = rng or random
        if rng.random() >= self.probability:
            return image
        if not 1 <= self.min_quality <= 94:
            raise ValueError("jpeg_min_quality must be between 1 and 94")
        quality = rng.randint(self.min_quality, 94)
        def compress(rgb):
            buffer = io.BytesIO()
            rgb.save(buffer, format="JPEG", quality=quality)
            buffer.seek(0)
            with Image.open(buffer) as jpg:
                return jpg.convert("RGB")
        return _apply_rgb(image, compress)


class GaussianNoise:
    def __init__(self, probability=0.25, std=0.035, *, min_std=0.005,
                 preserve_black_background=False):
        self.probability, self.std, self.min_std = probability, std, min_std
        self.preserve_black_background = bool(preserve_black_background)

    def __call__(self, tensor, *, rng=None, generator=None):
        rng = rng or random
        if rng.random() >= self.probability:
            return tensor
        std = rng.uniform(min(self.min_std, self.std), self.std)
        noise = torch.randn(tensor.shape, dtype=tensor.dtype, device=tensor.device, generator=generator)
        if self.preserve_black_background:
            # Synthetic sensor noise should not fill the deliberately black
            # letterbox/segmentation background with invented colored pixels.
            # Use the pre-noise RGB intensity rather than a package bounding box.
            noise = noise * (tensor.amax(dim=0, keepdim=True) > 2.0 / 255.0)
        return (tensor + noise * std).clamp(0, 1)


class ImpulseNoise:
    """Occasional black/white corrupted pixels (salt-and-pepper sensor artifacts)."""
    def __init__(self, probability=0.20, max_fraction=0.025, *, preserve_black_background=False):
        self.probability = probability
        self.max_fraction = max_fraction
        self.preserve_black_background = bool(preserve_black_background)

    def __call__(self, tensor):
        if random.random() >= self.probability:
            return tensor
        amount = random.uniform(0.001, self.max_fraction)
        corrupted = torch.rand((1, *tensor.shape[1:]), device=tensor.device) < amount
        if self.preserve_black_background:
            corrupted &= tensor.amax(dim=0, keepdim=True) > 2.0 / 255.0
        white = (torch.rand((1, *tensor.shape[1:]), device=tensor.device) < 0.5).to(tensor.dtype)
        return torch.where(corrupted, white.expand_as(tensor), tensor)




def _alpha_random_erasing(image: Image.Image, area_range):
    """Optional occluder: remove pixels from alpha instead of painting RGB black."""
    result = image.convert('RGBA').copy()
    w, h = result.size
    if w < 3 or h < 3:
        return result
    area = random.uniform(*area_range) * w * h
    ratio = math.exp(random.uniform(math.log(0.3), math.log(3.3)))
    cw = min(w - 1, max(1, round(math.sqrt(area * ratio))))
    ch = min(h - 1, max(1, round(math.sqrt(area / ratio))))
    x = random.randint(0, w - cw)
    y = random.randint(0, h - ch)
    ImageDraw.Draw(result).rectangle((x, y, x + cw - 1, y + ch - 1), fill=(0,0,0,0))
    return result

class RandomInteriorOcclusion:
    """Hide small interior patches, centered on actual foreground pixels.

    The object remains at the same scale. For RGBA cutouts alpha is erased;
    for RGB input patches become black. Keeps at least 70% of the original
    foreground to avoid deleting a whole product. Disabled by default.
    """

    def __init__(self, probability=0.0, fraction=(0.04, 0.12), count=(1, 2)):
        self.probability = float(probability)
        self.fraction = tuple(map(float, fraction))
        self.count = tuple(map(int, count))
        if not 0 <= self.probability <= 1:
            raise ValueError('interior_occlusion_p must be in [0,1]')
        if len(self.fraction) != 2 or not 0 < self.fraction[0] <= self.fraction[1] <= 0.25:
            raise ValueError('interior_occlusion_fraction must be positive [min,max] <=0.25')
        if len(self.count) != 2 or not 1 <= self.count[0] <= self.count[1] <= 5:
            raise ValueError('interior_occlusion_count must be integers [min,max] in 1..5')

    def __call__(self, image: Image.Image, *, rng=None):
        rng = rng or random
        if rng.random() >= self.probability:
            return image
        rgba = _is_rgba(image)
        if rgba:
            foreground = np.asarray(image.getchannel('A')) > 0
        else:
            foreground = np.asarray(image.convert('RGB')).max(axis=2) > 3
        ys, xs = np.nonzero(foreground)
        if len(xs) < 25:
            return image
        x0, y0, x1, y1 = _foreground_bounds(image)
        object_area = len(xs)
        width, height = x1 - x0, y1 - y0
        output = image.copy()
        visible = foreground.copy()
        painter = ImageDraw.Draw(output)
        fill = (0, 0, 0, 0) if rgba else (0, 0, 0)
        for _ in range(rng.randint(*self.count)):
            for attempt in range(12):
                # Approximate occlusion target relative to actual foreground area,
                # not the letterboxed canvas area.
                area = rng.uniform(*self.fraction) * object_area
                ratio = math.exp(rng.uniform(math.log(0.5), math.log(2.0)))
                ow = min(width, max(1, round(math.sqrt(area * ratio))))
                oh = min(height, max(1, round(math.sqrt(area / ratio))))
                i = rng.randrange(len(xs))
                left = min(max(x0, int(xs[i]) - ow // 2), x1 - ow)
                top = min(max(y0, int(ys[i]) - oh // 2), y1 - oh)
                subset = visible[top:top + oh, left:left + ow]
                removed = int(subset.sum())
                if removed < max(1, round(0.01 * object_area)):
                    continue
                if visible.sum() - removed < 0.70 * object_area:
                    continue
                painter.rectangle((left, top, left + ow - 1, top + oh - 1), fill=fill)
                subset[:] = False
                break
        return output


class RandomGlareReduction:
    """Occasionally attenuate *small, locally bright, nearly neutral* specular spots.

    This is a conservative training augmentation, not image restoration: clipped
    pixels have lost information. Flat white labels/wrappers typically fail the
    local-contrast test; narrow white print can still be affected, so leave the
    probability low. RGBA alpha is never changed (handled by `_apply_rgb`).
    No OpenCV or third-party inpainting dependency is required.
    """

    def __init__(self, probability: float = 0.0, strength=(0.35, 0.75), *,
                 brightness_threshold: float = 0.94,
                 local_contrast: float = 0.16,
                 max_fraction: float = 0.025,
                 filter_size: int = 9):
        self.probability = float(probability)
        self.strength = tuple(map(float, strength))
        self.brightness_threshold = float(brightness_threshold)
        self.local_contrast = float(local_contrast)
        self.max_fraction = float(max_fraction)
        self.filter_size = int(filter_size)
        if not 0 <= self.probability <= 1:
            raise ValueError('glare_reduction_p must be in [0,1]')
        if len(self.strength) != 2 or not 0 <= self.strength[0] <= self.strength[1] <= 1:
            raise ValueError('glare_reduction_strength must be [min,max] in [0,1]')
        if not 0 < self.brightness_threshold <= 1:
            raise ValueError('glare_reduction_brightness_threshold must be in (0,1]')
        if not 0 <= self.local_contrast <= 1:
            raise ValueError('glare_reduction_local_contrast must be in [0,1]')
        if not 0 < self.max_fraction < 1:
            raise ValueError('glare_reduction_max_fraction must be in (0,1)')
        if self.filter_size < 3 or self.filter_size % 2 != 1:
            raise ValueError('glare_reduction_filter_size must be an odd integer >=3')

    def __call__(self, image: Image.Image, *, rng=None):
        rng = rng or random
        if rng.random() >= self.probability:
            return image
        if _is_rgba(image):
            # Preserve segmentation alpha exactly; do not blend it into RGB.
            alpha = image.getchannel('A')
        else:
            alpha = None
        rgb_image = image.convert('RGB')
        rgb = np.asarray(rgb_image, dtype=np.float32)
        reference = np.asarray(
            rgb_image.filter(ImageFilter.MedianFilter(size=self.filter_size)),
            dtype=np.float32,
        )
        hi = rgb.max(axis=2)
        lo = rgb.min(axis=2)
        neutral = (hi - lo) <= 0.18 * hi.clip(min=1.0)
        spot = ((hi >= self.brightness_threshold * 255.0)
                & (hi - reference.max(axis=2) >= self.local_contrast * 255.0)
                & neutral)
        if alpha is not None:
            spot &= np.asarray(alpha, dtype=np.uint8) >= 128
        fraction = float(spot.mean())
        if fraction < 1.0 / spot.size or fraction > self.max_fraction:
            return image
        # Feather only this small candidate mask to avoid sharp restoration
        # edges. Median estimates the surrounding color, not lost image detail.
        matte = Image.fromarray(spot.astype(np.uint8) * 255, 'L')
        matte = matte.filter(ImageFilter.GaussianBlur(radius=0.65))
        blend = np.asarray(matte, dtype=np.float32)[..., None] / 255.0
        blend *= rng.uniform(*self.strength)
        output = np.clip(rgb * (1.0 - blend) + reference * blend + 0.5, 0, 255).astype(np.uint8)
        result = Image.fromarray(output, 'RGB')
        if alpha is not None:
            result.putalpha(alpha)
        return result


class SKUTrainTransform:
    uses_rgba = True

    def __init__(self, image_size, mean, std, cfg, *, return_mask=False):
        self.return_mask = bool(return_mask)
        self.size = image_size
        self.cfg = cfg
        self.perspective = T.RandomPerspective(distortion_scale=cfg.get("perspective_strength", 0.12), p=cfg.get("perspective_p", 0.15), fill=0)
        self.affine = T.RandomAffine(degrees=cfg.get("rotation_degrees", 10),
                                     translate=(cfg.get("translate", 0.08),) * 2,
                                     scale=tuple(cfg.get("affine_scale", [0.85, 1.15])),
                                     shear=cfg.get("shear_degrees", 5), fill=0,
                                     interpolation=InterpolationMode.BICUBIC)
        self.color = T.ColorJitter(brightness=tuple(cfg.get("brightness", [0.45, 1.55])),
                                   contrast=tuple(cfg.get("contrast", [0.7, 1.3])),
                                   saturation=tuple(cfg.get("saturation", [0.75, 1.25])),
                                   hue=cfg.get("hue", 0.035))
        self.partial_occlusion = PartialVisibilityOcclusion(
            cfg.get("partial_occlusion_p", 0.0),
            cfg.get("partial_occlusion_fraction", [0.25, 0.50]),
            cfg.get("partial_occlusion_severe_p", 0.0),
            cfg.get("partial_occlusion_severe_fraction", [0.50, 0.65]),
        )
        self.partial_crop = PartialVisibilityCrop(
            cfg.get("partial_crop_p", 0.0),
            cfg.get("partial_crop_fraction", [0.2, 0.48]),
            cfg.get("partial_crop_severe_p", 0.0),
            cfg.get("partial_crop_severe_fraction", [0.48, 0.63]),
        )
        if self.partial_crop.probability + self.partial_occlusion.probability > 1:
            raise ValueError("partial_crop_p + partial_occlusion_p must be <= 1")
        self.interior_occlusion = RandomInteriorOcclusion(
            cfg.get('interior_occlusion_p', 0.0),
            cfg.get('interior_occlusion_fraction', [0.04, 0.12]),
            cfg.get('interior_occlusion_count', [1, 2]),
        )
        self.glare_reduction = RandomGlareReduction(
            cfg.get('glare_reduction_p', 0.0),
            cfg.get('glare_reduction_strength', [0.35, 0.75]),
            brightness_threshold=cfg.get('glare_reduction_brightness_threshold', 0.94),
            local_contrast=cfg.get('glare_reduction_local_contrast', 0.16),
            max_fraction=cfg.get('glare_reduction_max_fraction', 0.025),
            filter_size=cfg.get('glare_reduction_filter_size', 9),
        )
        self.lowlight = LuminanceExposure(
            cfg.get("lowlight_p", 0.0),
            cfg.get("lowlight_exposure", [0.45, 1.08]),
            cfg.get("lowlight_gamma", [0.9, 1.35]),
            cfg.get("lowlight_shadow_p", 0.0),
            cfg.get("lowlight_shadow_strength", [0.15, 0.45]),
            shadow_style=cfg.get("lowlight_shadow_style", "directional"),
            shadow_count=cfg.get("lowlight_shadow_count", [1, 1]),
            shadow_softness=cfg.get("lowlight_shadow_softness", [0.05, 0.20]),
            shadow_width=cfg.get("lowlight_shadow_width", [0.18, 0.48]),
            highlight_p=cfg.get("lowlight_highlight_p", 0.0),
            highlight_strength=cfg.get("lowlight_highlight_strength", [0.05, 0.16]),
        )
        self.grey = T.RandomGrayscale(p=cfg.get("grayscale_p", 0.05))
        self.autocontrast = T.RandomAutocontrast(p=cfg.get("autocontrast_p", 0.10))
        self.sharpness = T.RandomAdjustSharpness(sharpness_factor=2.0, p=cfg.get("sharpness_p", 0.15))
        self.blur = T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.6))
        self.jpeg = JPEGCompression(cfg.get("jpeg_p", 0.12), cfg.get("jpeg_min_quality", 40))
        self.lowres = LowResolutionDegradation(cfg.get("lowres_p", 0.75),
                                               cfg.get("lowres_min_side_px", 8),
                                               cfg.get("lowres_max_side_px", 96),
                                               cfg.get("lowres_double_pass_p", 0.25))
        self.noise = GaussianNoise(
            cfg.get("noise_p", 0.35), cfg.get("noise_std", 0.065),
            preserve_black_background=cfg.get("noise_preserve_black_background", False))
        self.impulse = ImpulseNoise(
            cfg.get("impulse_noise_p", 0.20), cfg.get("impulse_noise_max_fraction", 0.025),
            preserve_black_background=cfg.get("noise_preserve_black_background", False))
        self.erase = T.RandomErasing(p=cfg.get("random_erasing_p", 0.22),
                                    scale=tuple(cfg.get("random_erasing_area", [0.02, 0.12])),
                                    ratio=(0.3, 3.3), value=0)
        self.crop = T.RandomResizedCrop((image_size, image_size),
                                        scale=tuple(cfg.get("random_crop_scale", [0.72, 1.0])),
                                        ratio=(0.85, 1.15), interpolation=InterpolationMode.BICUBIC)
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean, std)

    def __call__(self, image):
        c = self.cfg
        # Use the exclusive crop/mask path only for configs that opt into partial
        # cropping. Older configs keep their original augmentation behavior.
        mode = None
        if self.partial_crop.probability > 0:
            image, mode = choose_partial_visibility(image, self.partial_crop, self.partial_occlusion)
            if mode is None:
                image = edge_crop(image, c.get("edge_crop_p", 0.45), c.get("edge_crop_max_fraction", 0.20))
                image = edge_occlude(image, c.get("edge_occlude_p", 0.20), c.get("edge_occlude_max_fraction", 0.14))
        else:
            image = edge_crop(image, c.get("edge_crop_p", 0.45), c.get("edge_crop_max_fraction", 0.20))
            image = edge_occlude(image, c.get("edge_occlude_p", 0.20), c.get("edge_occlude_max_fraction", 0.14))
            image = self.partial_occlusion(image)
        image = letterbox(image, self.size, random_offset=c.get("random_position", 0.25))
        if mode is None and random.random() < c.get("random_resized_crop_p", 0.30):
            image = self.crop(image)
        if random.random() < c.get("hflip_p", 0.05):
            image = ImageOps.mirror(image)
        if random.random() < c.get("vflip_p", 0.0):
            image = ImageOps.flip(image)
        if random.random() < c.get("affine_p", 0.60):
            image = self.affine(image)
        image = self.perspective(image)
        if random.random() < c.get("color_jitter_p", 0.85):
            image = _apply_rgb(image, self.color)
        # Small foreground-centered masks model local hand / neighboring-SKU occlusions.
        # For RGBA, erase alpha rather than painting dark pixels as object texture.
        image = self.interior_occlusion(image)
        # Reduce occasional camera glints before generating *new* lighting
        # variation. This is RGB-only; _apply_rgb preserves the original alpha.
        image = _apply_rgb(image, self.glare_reduction)
        image = self.lowlight(image)
        image = _apply_rgb(image, self.autocontrast)
        image = _apply_rgb(image, self.sharpness)
        image = _apply_rgb(image, self.grey)
        image = add_black_padding(image, _padding_pixels(c, self.size))
        image = self.lowres(image)
        if random.random() < c.get("blur_p", 0.12):
            image = _apply_rgb(image, self.blur)
        image = self.jpeg(image)
        if self.return_mask:
            # Unlike RGB RandomErasing, alpha masking means occluded features
            # are excluded by masked pooling, including for black packaging.
            if random.random() < c.get("random_erasing_p", 0.0):
                image = _alpha_random_erasing(image, c.get("random_erasing_area", [0.02, 0.12]))
            rgb, alpha = _final_black_matte(image, self.to_tensor,
                                          noise=self.noise, impulse=self.impulse,
                                          return_mask=True)
            if alpha.sum() < 1.0:
                raise ValueError("Augmentation removed all visible pixels")
            # Outside alpha, normalized RGB is zero (ImageNet-mean fill), NOT
            # the normalized value of literal black. Alpha is kept separately.
            return torch.cat((self.normalize(rgb) * alpha, alpha), dim=0)
        tensor = _final_black_matte(image, self.to_tensor,
                                    noise=self.noise, impulse=self.impulse, erase=self.erase)
        return self.normalize(tensor)


_TRAIN_AUGMENT_OPTIONS = frozenset({
    'affine_p',
    'affine_scale',
    'autocontrast_p',
    'blur_p',
    'brightness',
    'color_jitter_p',
    'contrast',
    'edge_crop_max_fraction',
    'edge_crop_p',
    'edge_occlude_max_fraction',
    'edge_occlude_p',
    'interior_occlusion_p',
    'interior_occlusion_fraction',
    'interior_occlusion_count',
    'glare_reduction_p',
    'glare_reduction_strength',
    'glare_reduction_brightness_threshold',
    'glare_reduction_local_contrast',
    'glare_reduction_max_fraction',
    'glare_reduction_filter_size',
    'grayscale_p',
    'hflip_p',
    'hue',
    'impulse_noise_max_fraction',
    'impulse_noise_p',
    'jpeg_min_quality',
    'jpeg_p',
    'lowlight_exposure',
    'lowlight_gamma',
    'lowlight_highlight_p',
    'lowlight_highlight_strength',
    'lowlight_p',
    'lowlight_shadow_count',
    'lowlight_shadow_p',
    'lowlight_shadow_softness',
    'lowlight_shadow_strength',
    'lowlight_shadow_style',
    'lowlight_shadow_width',
    'lowres_double_pass_p',
    'lowres_max_side_px',
    'lowres_min_side_px',
    'lowres_p',
    'noise_p',
    'noise_preserve_black_background',
    'noise_std',
    'partial_crop_fraction',
    'partial_crop_p',
    'partial_crop_severe_fraction',
    'partial_crop_severe_p',
    'partial_occlusion_fraction',
    'partial_occlusion_p',
    'partial_occlusion_severe_fraction',
    'partial_occlusion_severe_p',
    'perspective_p',
    'perspective_strength',
    'random_crop_scale',
    'random_erasing_area',
    'random_erasing_p',
    'random_position',
    'random_resized_crop_p',
    'rotation_degrees',
    'saturation',
    'sharpness_p',
    'shear_degrees',
    'translate',
    'vflip_p',
})

class SKUClassConditionalTrainTransform:
    """Training-only per-SKU overrides, leaving validation and inference unchanged.

    All unspecified augmentation values are inherited from the global config.
    The source folder name determines which override applies; this wrapper
    keeps one transform instance per class rather than rebuilding per sample.
    """
    needs_class_name = True
    uses_rgba = True

    def __init__(self, image_size, mean, std, cfg, *, known_classes=None):
        self.default = SKUTrainTransform(image_size, mean, std, cfg)
        overrides = cfg.get("class_overrides", {})
        if not isinstance(overrides, dict):
            raise ValueError("augment.class_overrides must be a mapping of class names to override settings")
        if known_classes is not None:
            unknown = set(overrides) - set(known_classes)
            if unknown:
                raise ValueError(f"augment.class_overrides references unknown dataset classes: {sorted(unknown)}")
        self.by_class = {}
        for class_name, settings in overrides.items():
            if not isinstance(class_name, str) or not class_name or not isinstance(settings, dict):
                raise ValueError("Each augment.class_overrides item must be a named class and a settings mapping")
            unsupported = set(settings) - _TRAIN_AUGMENT_OPTIONS
            if unsupported:
                raise ValueError(f"Unknown augmentation settings for {class_name}: {sorted(unsupported)}")
            merged = {k: v for k, v in cfg.items() if k != "class_overrides"}
            merged.update(settings)
            self.by_class[class_name] = SKUTrainTransform(image_size, mean, std, merged)

    def __call__(self, image, *, class_name):
        return self.by_class.get(class_name, self.default)(image)


class SKUEvalTransform:
    """Clean, unmodified validation + production/inference normalization."""
    def __init__(self, image_size, mean, std):
        self.size = image_size
        self.transform = T.Compose([T.ToTensor(), T.Normalize(mean, std)])

    def __call__(self, image):
        return self.transform(letterbox(_black_composite(image), self.size))


class SKURobustEvalTransform:
    """Mild corruptions, deterministic per original filename and configured seed.

    Does not mutate global RNGs, and therefore remains identical with workers>0,
    across epochs and across repeated `sku-cls-eval` calls.
    """
    needs_sample_key = True
    uses_rgba = True

    def __init__(self, image_size, mean, std, cfg=None, seed=42):
        self.size = image_size
        self.cfg = cfg or {}
        self.seed = int(seed)
        self.lowres = LowResolutionDegradation(self.cfg.get("lowres_p", 0.65),
                                               self.cfg.get("lowres_min_side_px", 48),
                                               self.cfg.get("lowres_max_side_px", 160),
                                               self.cfg.get("lowres_double_pass_p", 0.0))
        self.partial_occlusion = PartialVisibilityOcclusion(
            self.cfg.get("partial_occlusion_p", 0.0),
            self.cfg.get("partial_occlusion_fraction", [0.25, 0.50]),
            self.cfg.get("partial_occlusion_severe_p", 0.0),
            self.cfg.get("partial_occlusion_severe_fraction", [0.50, 0.65]),
        )
        self.partial_crop = PartialVisibilityCrop(
            self.cfg.get("partial_crop_p", 0.0),
            self.cfg.get("partial_crop_fraction", [0.2, 0.48]),
            self.cfg.get("partial_crop_severe_p", 0.0),
            self.cfg.get("partial_crop_severe_fraction", [0.48, 0.63]),
        )
        if self.partial_crop.probability + self.partial_occlusion.probability > 1:
            raise ValueError("partial_crop_p + partial_occlusion_p must be <= 1")
        self.lowlight = LuminanceExposure(
            self.cfg.get("lowlight_p", 0.0),
            self.cfg.get("lowlight_exposure", [0.45, 1.08]),
            self.cfg.get("lowlight_gamma", [0.9, 1.35]),
            self.cfg.get("lowlight_shadow_p", 0.0),
            self.cfg.get("lowlight_shadow_strength", [0.15, 0.45]),
            shadow_style=self.cfg.get("lowlight_shadow_style", "directional"),
            shadow_count=self.cfg.get("lowlight_shadow_count", [1, 1]),
            shadow_softness=self.cfg.get("lowlight_shadow_softness", [0.05, 0.20]),
            shadow_width=self.cfg.get("lowlight_shadow_width", [0.18, 0.48]),
            highlight_p=self.cfg.get("lowlight_highlight_p", 0.0),
            highlight_strength=self.cfg.get("lowlight_highlight_strength", [0.05, 0.16]),
        )
        self.jpeg = JPEGCompression(self.cfg.get("jpeg_p", 0.20), self.cfg.get("jpeg_min_quality", 70))
        self.noise = GaussianNoise(self.cfg.get("noise_p", 0.65), self.cfg.get("noise_std", 0.018),
                                   min_std=0.003,
                                   preserve_black_background=self.cfg.get("noise_preserve_black_background", False))
        self.to_tensor = T.ToTensor()
        self.normalize = T.Normalize(mean, std)

    def __call__(self, image, *, sample_key=""):
        hash_bytes = hashlib.sha256(f"{self.seed}|{sample_key}".encode("utf-8")).digest()
        value = int.from_bytes(hash_bytes[:8], "little")
        rng = random.Random(value)
        generator = torch.Generator(device="cpu").manual_seed(value % (2 ** 63))
        c = self.cfg
        if self.partial_crop.probability > 0:
            image, mode = choose_partial_visibility(image, self.partial_crop, self.partial_occlusion, rng=rng)
            if mode is None:
                image = edge_crop(image, c.get("edge_crop_p", 0.45), c.get("edge_crop_max_fraction", 0.07), rng=rng)
        else:
            image = edge_crop(image, c.get("edge_crop_p", 0.45), c.get("edge_crop_max_fraction", 0.07), rng=rng)
            image = self.partial_occlusion(image, rng=rng)
        image = letterbox(image, self.size)
        if rng.random() < c.get("brightness_p", 0.35):
            gain = rng.uniform(*c.get("brightness", [0.88, 1.12]))
            image = _apply_rgb(image, lambda rgb: ImageEnhance.Brightness(rgb).enhance(gain))
        if rng.random() < c.get("contrast_p", 0.25):
            factor = rng.uniform(*c.get("contrast", [0.92, 1.08]))
            image = _apply_rgb(image, lambda rgb: ImageEnhance.Contrast(rgb).enhance(factor))
        image = self.lowlight(image, rng=rng)
        image = add_black_padding(image, _padding_pixels(c, self.size, rng=rng))
        image = self.lowres(image, rng=rng)
        image = self.jpeg(image, rng=rng)
        tensor = _final_black_matte(image, self.to_tensor, noise=self.noise,
                                    rng=rng, generator=generator)
        return self.normalize(tensor)
