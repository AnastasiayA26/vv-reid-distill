"""Deterministic cutout preprocessing shared by training, validation and inference.

The caller supplies a *pre-segmented* SKU cutout. We do not run a segmenter,
threshold image colors, or infer an alpha mask from dark packaging. RGBA alpha
is composited onto black, then the whole cutout is aspect-ratio-preserved inside
an image_size x image_size black canvas with a fixed output-space border.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageOps


DEFAULT_PREPROCESSING = {"mode": "stretch", "padding_px": 0, "background": "black"}


def normalize_preprocessing(config: dict | None, image_size: int) -> dict:
    options = {**DEFAULT_PREPROCESSING, **(config or {})}
    mode = str(options['mode']).lower()
    if mode not in ('stretch', 'letterbox'):
        raise ValueError(f"Unknown preprocessing mode {mode!r}; expected stretch or letterbox")
    pad = int(options['padding_px'])
    if pad < 0 or pad * 2 >= image_size:
        raise ValueError(f"padding_px must be >= 0 and < image_size / 2 ({image_size // 2})")
    if mode == 'stretch' and pad:
        raise ValueError('padding_px requires mode: letterbox')
    if str(options['background']).lower() != 'black':
        raise ValueError('Only background: black is supported by this SKU cutout pipeline')
    return {'mode': mode, 'padding_px': pad, 'background': 'black'}


def composite_alpha_black(image: Image.Image) -> Image.Image:
    """Return RGB cutout, compositing transparent and translucent pixels on black."""
    image = ImageOps.exif_transpose(image)
    if 'A' in image.getbands() or 'transparency' in image.info:
        foreground = image.convert('RGBA')
        background = Image.new('RGBA', foreground.size, (0, 0, 0, 255))
        return Image.alpha_composite(background, foreground).convert('RGB')
    return image.convert('RGB')


class CutoutLetterbox:
    """Fit a whole cutout into a square, preserving aspect ratio and a black border.

    Padding is measured in FINAL model-input pixels. For example, 224x224 and
    padding_px=16 fits the cutout inside a centered 192x192 area. We never trim
    black pixels already in the image: custom cutouts are trusted inputs and
    their existing backgrounds/content are not modified or segmented again.
    """
    def __init__(self, image_size: int, padding_px: int = 16):
        self.image_size = int(image_size)
        self.padding_px = int(padding_px)
        normalize_preprocessing({'mode': 'letterbox', 'padding_px': self.padding_px}, self.image_size)

    def apply_with_box(self, image: Image.Image) -> tuple[Image.Image, tuple[int, int, int, int]]:
        """Return the letterboxed RGB image and the exact non-letterbox content rectangle.

        The rectangle includes any black pixels already inside the provided cutout;
        it is NOT a segmentation-derived bounding box. It allows training to
        augment preprocessed copies without recursively adding black borders.
        """
        image = composite_alpha_black(image)
        inner = self.image_size - 2 * self.padding_px
        scaled = ImageOps.contain(image, (inner, inner), method=Image.Resampling.BICUBIC)
        canvas = Image.new('RGB', (self.image_size, self.image_size), (0, 0, 0))
        x = (self.image_size - scaled.width) // 2
        y = (self.image_size - scaled.height) // 2
        canvas.paste(scaled, (x, y))
        return canvas, (x, y, x + scaled.width, y + scaled.height)

    def __call__(self, image: Image.Image) -> Image.Image:
        return self.apply_with_box(image)[0]


def preprocess_cutout(image: Image.Image, image_size: int, config: dict | None) -> Image.Image:
    settings = normalize_preprocessing(config, image_size)
    image = composite_alpha_black(image)
    if settings['mode'] == 'letterbox':
        return CutoutLetterbox(image_size, settings['padding_px'])(image)
    return image.resize((image_size, image_size), Image.Resampling.BICUBIC)


def preview_from_config(config_path: Path, image_path: Path, output_path: Path, padding_px: int | None = None):
    from .utils import load_yaml
    config = load_yaml(config_path)
    dcfg = config['data']
    size = int(dcfg['image_size'])
    pre = dict(dcfg.get('preprocessing', {}))
    if padding_px is not None:
        pre.update({'mode': 'letterbox', 'padding_px': int(padding_px), 'background': 'black'})
    with Image.open(image_path) as img:
        result = preprocess_cutout(img, size, pre)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.save(output_path)
    print(f'[preprocess] {image_path} -> {output_path}; {result.size}, {normalize_preprocessing(pre, size)}')


def main():
    import argparse
    p = argparse.ArgumentParser(description='Preview exact SKU ReID cutout resize+black padding (before normalization)')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--input', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--padding-px', type=int, default=None)
    args = p.parse_args()
    preview_from_config(args.config, args.input, args.output, args.padding_px)


if __name__ == '__main__':
    main()
