from __future__ import annotations

from io import BytesIO

import torch
from PIL import Image, ImageDraw
from torchvision import transforms as T

from .preprocessing import CutoutLetterbox, normalize_preprocessing


def _rand() -> float:
    return float(torch.rand(()).item())


def _uniform(low: float, high: float) -> float:
    if high <= low:
        return float(low)
    return float(torch.empty(()).uniform_(low, high).item())


class RandomEdgeCut:
    """Randomly remove content from the left/right/top/bottom edges.

    This is intended to mimic imperfect detector/segmentation crops and partial
    visibility on shelves. Each side is sampled independently, but at least one
    side is cut whenever the transform fires.
    """

    def __init__(
        self,
        p: float = 0.70,
        side_p: float = 0.55,
        min_fraction: float = 0.02,
        max_fraction: float = 0.18,
        min_remaining: float = 0.55,
    ):
        self.p = float(p)
        self.side_p = float(side_p)
        self.min_fraction = float(min_fraction)
        self.max_fraction = float(max_fraction)
        self.min_remaining = float(min_remaining)
        if not 0.0 <= self.p <= 1.0:
            raise ValueError("p must be in [0, 1]")
        if not 0.0 <= self.side_p <= 1.0:
            raise ValueError("side_p must be in [0, 1]")
        if not 0.0 <= self.min_fraction <= self.max_fraction < 0.5:
            raise ValueError("Require 0 <= min_fraction <= max_fraction < 0.5")
        if not 0.1 <= self.min_remaining <= 1.0:
            raise ValueError("min_remaining must be in [0.1, 1]")

    def __call__(self, image: Image.Image) -> Image.Image:
        if _rand() >= self.p:
            return image

        enabled = [_rand() < self.side_p for _ in range(4)]  # L, R, T, B
        if not any(enabled):
            enabled[int(torch.randint(0, 4, ()).item())] = True

        cuts = [
            _uniform(self.min_fraction, self.max_fraction) if on else 0.0
            for on in enabled
        ]
        left, right, top, bottom = cuts

        # Keep a useful amount of the product visible even when opposite sides
        # are selected at the same time.
        max_pair = 1.0 - self.min_remaining
        horizontal = left + right
        if horizontal > max_pair and horizontal > 0:
            s = max_pair / horizontal
            left *= s
            right *= s
        vertical = top + bottom
        if vertical > max_pair and vertical > 0:
            s = max_pair / vertical
            top *= s
            bottom *= s

        width, height = image.size
        x0 = min(width - 2, max(0, int(round(width * left))))
        x1 = max(x0 + 1, min(width, int(round(width * (1.0 - right)))))
        y0 = min(height - 2, max(0, int(round(height * top))))
        y1 = max(y0 + 1, min(height, int(round(height * (1.0 - bottom)))))
        return image.crop((x0, y0, x1, y1))


class RandomPartialCrop:
    """Simulate a detector crop which includes only part of a product.

    Each invocation chooses a random in-frame subrectangle; the later letterbox
    resizes the remaining object back into the encoder input. This is different
    from T.RandomErasing, which overlays an occluding object instead.
    """

    def __init__(self, p: float = 0.45, min_scale: float = 0.58,
                 max_scale: float = 0.95):
        self.p = float(p)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        if not 0 <= self.p <= 1:
            raise ValueError("partial_crop_p must be in [0,1]")
        if not (0 < self.min_scale <= self.max_scale <= 1):
            raise ValueError("partial_crop_min_scale/max_scale must satisfy 0 < min <= max <= 1")

    def __call__(self, image: Image.Image) -> Image.Image:
        if _rand() >= self.p:
            return image
        w, h = image.size
        if w < 3 or h < 3:
            return image
        # Independent horizontal/vertical crop; corner, vertical and horizontal
        # truncations all occur without requiring a specific SKU viewpoint.
        frac_w = _uniform(self.min_scale, self.max_scale)
        frac_h = _uniform(self.min_scale, self.max_scale)
        tw = max(2, min(w, round(w * frac_w)))
        th = max(2, min(h, round(h * frac_h)))
        x0 = int(torch.randint(0, w - tw + 1, ()).item())
        y0 = int(torch.randint(0, h - th + 1, ()).item())
        return image.crop((x0, y0, x0 + tw, y0 + th))


class RandomAnisotropicStretch:
    """Simulate non-uniform cropping/resizing or imperfect camera perspective."""

    def __init__(self, p: float = 0.45, min_scale: float = 0.70,
                 max_scale: float = 1.35):
        self.p = float(p)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        if not 0 <= self.p <= 1 or not (0 < self.min_scale <= self.max_scale):
            raise ValueError("invalid stretch probability or scaling range")

    def __call__(self, image: Image.Image) -> Image.Image:
        if _rand() >= self.p:
            return image
        fw = _uniform(self.min_scale, self.max_scale)
        fh = _uniform(self.min_scale, self.max_scale)
        return image.resize((max(2, round(image.width * fw)),
                             max(2, round(image.height * fh))), Image.Resampling.BICUBIC)


class RandomBlackOcclusion:
    """Hide rectangular portions of the object to mimic real shelf occlusion.

    Deliberately apply before resizing so rectangles scale with the product.
    Black is used because the downstream mask-based crop background is black.
    This changes labels ONLY through data augmentation, not the input manifest.
    """

    def __init__(self, p: float = 0.35, min_area: float = 0.025,
                 max_area: float = 0.16, max_rectangles: int = 2):
        self.p = float(p)
        self.min_area = float(min_area)
        self.max_area = float(max_area)
        self.max_rectangles = int(max_rectangles)
        if not 0 <= self.p <= 1 or not (0 < self.min_area <= self.max_area < 0.5):
            raise ValueError("invalid occlusion probability or area range")
        if self.max_rectangles < 1:
            raise ValueError("occlusion_max_rectangles must be >=1")

    def __call__(self, image: Image.Image) -> Image.Image:
        if _rand() >= self.p:
            return image
        result = image.copy().convert("RGB")
        draw = ImageDraw.Draw(result)
        count = int(torch.randint(1, self.max_rectangles + 1, ()).item())
        for _ in range(count):
            area = _uniform(self.min_area, self.max_area)
            ratio = _uniform(0.35, 2.85)
            width = max(1, min(result.width, round((area * result.width * result.height * ratio) ** 0.5)))
            height = max(1, min(result.height, round((area * result.width * result.height / ratio) ** 0.5)))
            x = int(torch.randint(0, result.width - width + 1, ()).item())
            y = int(torch.randint(0, result.height - height + 1, ()).item())
            draw.rectangle((x, y, x + width - 1, y + height - 1), fill=(0, 0, 0))
        return result


class RandomJPEGCompression:
    """Round-trip a PIL image through JPEG to mimic camera/stream compression."""

    def __init__(self, p: float = 0.12, quality_min: int = 55, quality_max: int = 95):
        self.p = float(p)
        self.quality_min = int(quality_min)
        self.quality_max = int(quality_max)
        if not 1 <= self.quality_min <= self.quality_max <= 100:
            raise ValueError("JPEG quality must satisfy 1 <= min <= max <= 100")

    def __call__(self, image: Image.Image) -> Image.Image:
        if _rand() >= self.p:
            return image
        quality = int(torch.randint(self.quality_min, self.quality_max + 1, ()).item())
        buffer = BytesIO()
        image.save(buffer, format="JPEG", quality=quality)
        buffer.seek(0)
        with Image.open(buffer) as decoded:
            return decoded.convert("RGB").copy()


class RandomDownscaleUpscale:
    """Simulate a lower-resolution camera crop without changing input dimensions.

    Downsample a model-size image to a randomly reduced resolution, then
    upsample it back. With letterboxed SKU cutouts, only the *inner* canvas is
    resampled, so the configured black border remains completely untouched.
    No segmentation or background estimation is performed.
    """

    _UPSCALE = {
        "bilinear": Image.Resampling.BILINEAR,
        "bicubic": Image.Resampling.BICUBIC,
        "nearest": Image.Resampling.NEAREST,
    }

    def __init__(
        self,
        p: float = 0.40,
        min_factor: float = 0.35,
        max_factor: float = 0.80,
        upsample: str = "bilinear",
        protected_border_px: int = 0,
    ):
        self.p = float(p)
        self.min_factor = float(min_factor)
        self.max_factor = float(max_factor)
        self.upsample = str(upsample).lower()
        self.protected_border_px = int(protected_border_px)
        if not 0.0 <= self.p <= 1.0:
            raise ValueError("downscale_p must be between 0 and 1")
        if not 0.0 < self.min_factor <= self.max_factor < 1.0:
            raise ValueError("downscale factors must satisfy 0 < min <= max < 1")
        if self.upsample not in self._UPSCALE:
            raise ValueError(f"downscale_upsample must be one of {tuple(self._UPSCALE)}")
        if self.protected_border_px < 0:
            raise ValueError("protected_border_px must be nonnegative")

    def __call__(self, image: Image.Image) -> Image.Image:
        if _rand() >= self.p:
            return image

        width, height = image.size
        pad = self.protected_border_px
        if pad * 2 >= min(width, height):
            raise ValueError("downscale augmentation: protected border is too wide")

        # Degrade at network-input resolution. Doing this before letterboxing
        # could be ineffective for very large original photographs, because a
        # later resize to 224 px would discard the simulated resolution loss.
        area = image.crop((pad, pad, width - pad, height - pad)) if pad else image
        factor = _uniform(self.min_factor, self.max_factor)
        small_size = (max(1, round(area.width * factor)), max(1, round(area.height * factor)))
        reduced = area.resize(small_size, resample=Image.Resampling.BOX)
        restored = reduced.resize(area.size, resample=self._UPSCALE[self.upsample])
        if not pad:
            return restored

        result = Image.new("RGB", image.size, (0, 0, 0))
        result.paste(restored, (pad, pad))
        return result


class AddGaussianNoise:
    """Add zero-mean Gaussian sensor noise to a [0, 1] tensor."""

    def __init__(self, p: float = 0.25, sigma_min: float = 0.005, sigma_max: float = 0.04, preserve_black: bool = False):
        self.p = float(p)
        self.sigma_min = float(sigma_min)
        self.sigma_max = float(sigma_max)
        self.preserve_black = bool(preserve_black)
        if self.sigma_min < 0 or self.sigma_max < self.sigma_min:
            raise ValueError("Require 0 <= sigma_min <= sigma_max")

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        if _rand() >= self.p:
            return tensor
        sigma = _uniform(self.sigma_min, self.sigma_max)
        if sigma == 0:
            return tensor
        noise = (tensor + torch.randn_like(tensor) * sigma).clamp_(0.0, 1.0)
        if self.preserve_black:
            noise = torch.where((tensor == 0).all(dim=0, keepdim=True), tensor, noise)
        return noise


def make_train_transform(
    image_size: int,
    mean=(0.485, 0.456, 0.406),
    std=(0.229, 0.224, 0.225),
    augmentation: dict | None = None,
    preprocessing: dict | None = None,
):
    a = dict(augmentation or {})
    pre = normalize_preprocessing(preprocessing, image_size)
    letterbox = pre["mode"] == "letterbox"
    if not bool(a.get("enabled", True)):
        return T.Compose([
            CutoutLetterbox(image_size, pre["padding_px"]) if letterbox else T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])

    transforms: list = []

    if float(a.get("partial_crop_p", 0.0)) > 0:
        transforms.append(RandomPartialCrop(
            p=float(a.get("partial_crop_p", 0.0)),
            min_scale=float(a.get("partial_crop_min_scale", 0.58)),
            max_scale=float(a.get("partial_crop_max_scale", 0.95)),
        ))
    if float(a.get("occlusion_p", 0.0)) > 0:
        transforms.append(RandomBlackOcclusion(
            p=float(a.get("occlusion_p", 0.0)),
            min_area=float(a.get("occlusion_min_area", 0.025)),
            max_area=float(a.get("occlusion_max_area", 0.16)),
            max_rectangles=int(a.get("occlusion_max_rectangles", 2)),
        ))
    if float(a.get("stretch_p", 0.0)) > 0:
        transforms.append(RandomAnisotropicStretch(
            p=float(a.get("stretch_p", 0.0)),
            min_scale=float(a.get("stretch_min_scale", 0.70)),
            max_scale=float(a.get("stretch_max_scale", 1.35)),
        ))

    transforms.append(RandomEdgeCut(
        p=float(a.get("edge_cut_p", 0.70)),
        side_p=float(a.get("edge_cut_side_p", 0.55)),
        min_fraction=float(a.get("edge_cut_min_fraction", 0.02)),
        max_fraction=float(a.get("edge_cut_max_fraction", 0.18)),
        min_remaining=float(a.get("edge_cut_min_remaining", 0.55)),
    ))

    # For pre-segmented cutouts, avoid resizing a rectangular package into a
    # square before the aspect-preserving letterbox. Edge cuts remain available.
    if not letterbox:
        # For square stretch preprocessing, random resized crop can accidentally
        # delete more of a tall/thin product before stretching. Allow disabling
        # it for a clean letterbox-vs-stretch comparison with the whole SKU kept.
        if bool(a.get("random_resized_crop_enabled", True)):
            transforms.append(T.RandomResizedCrop(
                image_size,
                scale=(float(a.get("crop_scale_min", 0.72)), float(a.get("crop_scale_max", 1.0))),
                ratio=(float(a.get("crop_ratio_min", 0.75)), float(a.get("crop_ratio_max", 1.33))),
                antialias=True,
            ))
        else:
            transforms.append(T.Resize(
                (image_size, image_size),
                interpolation=T.InterpolationMode.BICUBIC,
                antialias=True,
            ))

    affine_p = float(a.get("affine_p", 0.35))
    if affine_p > 0:
        transforms.append(T.RandomApply([
            T.RandomAffine(
                degrees=float(a.get("rotation_deg", 7.0)),
                translate=(float(a.get("translate", 0.04)), float(a.get("translate", 0.04))),
                scale=(float(a.get("affine_scale_min", 0.92)), float(a.get("affine_scale_max", 1.08))),
                shear=float(a.get("shear_deg", 3.0)),
                interpolation=T.InterpolationMode.BILINEAR,
            )
        ], p=affine_p))

    hflip_p = float(a.get("horizontal_flip_p", 0.0))
    if hflip_p > 0:
        transforms.append(T.RandomHorizontalFlip(hflip_p))

    perspective_p = float(a.get("perspective_p", 0.25))
    if perspective_p > 0:
        transforms.append(T.RandomPerspective(
            distortion_scale=float(a.get("perspective_distortion", 0.16)),
            p=perspective_p,
            interpolation=T.InterpolationMode.BILINEAR,
        ))

    color_p = float(a.get("color_jitter_p", 0.75))
    if color_p > 0:
        transforms.append(T.RandomApply([
            T.ColorJitter(
                brightness=float(a.get("brightness", 0.30)),
                contrast=float(a.get("contrast", 0.30)),
                saturation=float(a.get("saturation", 0.25)),
                hue=float(a.get("hue", 0.04)),
            )
        ], p=color_p))

    autocontrast_p = float(a.get("autocontrast_p", 0.05))
    if autocontrast_p > 0:
        transforms.append(T.RandomAutocontrast(p=autocontrast_p))

    grayscale_p = float(a.get("grayscale_p", 0.02))
    if grayscale_p > 0:
        transforms.append(T.RandomGrayscale(p=grayscale_p))

    blur_p = float(a.get("blur_p", 0.12))
    if blur_p > 0:
        transforms.append(T.RandomApply([
            T.GaussianBlur(kernel_size=3, sigma=(float(a.get("blur_sigma_min", 0.1)), float(a.get("blur_sigma_max", 1.2))))
        ], p=blur_p))

    jpeg_p = float(a.get("jpeg_p", 0.12))
    if jpeg_p > 0:
        transforms.append(RandomJPEGCompression(
            p=jpeg_p,
            quality_min=int(a.get("jpeg_quality_min", 55)),
            quality_max=int(a.get("jpeg_quality_max", 95)),
        ))

    if letterbox:
        transforms.append(CutoutLetterbox(image_size, pre["padding_px"]))

    # Apply after the final spatial resize/letterbox: downsample the image as
    # the encoder sees it, then upsample to the same model input resolution.
    # Evaluation/inference never use this training-only augmentation.
    downscale_p = float(a.get("downscale_p", 0.0))
    if downscale_p > 0:
        transforms.append(RandomDownscaleUpscale(
            p=downscale_p,
            min_factor=float(a.get("downscale_min_factor", 0.35)),
            max_factor=float(a.get("downscale_max_factor", 0.80)),
            upsample=str(a.get("downscale_upsample", "bilinear")),
            protected_border_px=int(pre["padding_px"]) if letterbox else 0,
        ))

    transforms.extend([
        T.ToTensor(),
        AddGaussianNoise(
            p=float(a.get("noise_p", 0.25)),
            sigma_min=float(a.get("noise_sigma_min", 0.005)),
            sigma_max=float(a.get("noise_sigma_max", 0.04)),
            preserve_black=letterbox,
        ),
    ])

    erasing_p = float(a.get("random_erasing_p", 0.20))
    if erasing_p > 0:
        transforms.append(T.RandomErasing(
            p=erasing_p,
            scale=(float(a.get("random_erasing_scale_min", 0.02)), float(a.get("random_erasing_scale_max", 0.12))),
            ratio=(float(a.get("random_erasing_ratio_min", 0.3)), float(a.get("random_erasing_ratio_max", 3.3))),
            value=float(a.get("random_erasing_value", 0.5)),
        ))

    transforms.append(T.Normalize(mean, std))
    return T.Compose(transforms)


def make_eval_transform(image_size: int, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225), preprocessing: dict | None = None):
    pre = normalize_preprocessing(preprocessing, image_size)
    return T.Compose([
        CutoutLetterbox(image_size, pre["padding_px"]) if pre["mode"] == "letterbox" else T.Resize((image_size, image_size), interpolation=T.InterpolationMode.BICUBIC, antialias=True),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])
