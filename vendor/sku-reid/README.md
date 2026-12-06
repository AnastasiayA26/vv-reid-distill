# Alpha-aware SKU ReID (new standalone project)

**NEW: Direct folder cutouts, larger ResNet101/ResNet152 and Swin Base/Large, and matching 3-channel RGB / 4-channel alpha ArcFace-only configs** are documented in [DIRECT_CUTOUTS_RGB_AND_LARGE_BACKBONES.md](DIRECT_CUTOUTS_RGB_AND_LARGE_BACKBONES.md). The ArcFace-only variants use **no validation** and save `best.pt` based on training ArcFace loss. RADIO keeps its own projection head; all ordinary CNN/Transformer variants use direct BNNeck. The legacy `resnet50_alpha_camera_v4.yaml` below is retained for backward compatibility and still uses extra losses and validation.


This is a separate fork of the supplied `sku-reid-main` with the **actual augmentation pipeline from `vv-sku-classifier`**, including the camera-shadows-v4 configuration, and an optional **alpha-masked global feature pooling** path for ReID. Existing ReID tools (training losses, unseen/target evaluation, Annoy, ONNX export, YOLO-GT evaluation) are retained. Legacy three-channel ReID configs continue to work.

## Why this is different from painting the background black

The RGB-only baseline composites RGBA over black *and then forgets which pixels were background*. A black SKU and an empty black region can become indistinguishable at the input level. There is no reliable way to reconstruct the segmentation from a flattened RGB image.

In **alpha mode**:

- Original RGB and its alpha are kept together during cropping, affine/perspective transforms, low-resolution resizing, simulated camera exposure, directional/cast/band shadows, highlights, JPEG, noise and occlusions.
- Black/transparent *new occlusions are encoded in alpha*, not just painted black. No other product is pasted in as an occluder.
- Output: **four channels** `x[:, :3] = normalize(rgb) * alpha`, `x[:, 3] = alpha`, where alpha is a float in `[0,1]`. Fully invisible pixels are filled with **0 in normalized RGB space** (approximately the ImageNet mean color before normalization), not an artificially black normalized input.
- The timm backbone computes an **NCHW spatial feature map**. Alpha is area-downsampled to that map and pooling is `sum(features * alpha_weights) / sum(alpha_weights)` rather than ordinary global average. Thus completely transparent feature locations do not contribute directly. The actual object may be black and **black foreground still gets full weight**. Partially transparent antialiasing remains fractional.
- A pixel convolution has a receptive field spanning neighboring pixels, so boundary features can still be affected by padding. Alpha-weighted pooling strongly reduces the problem but is not perfectly mask-isolated attention. Training and inference must both use the new method.

**Important:** This is a new checkpoint/input contract, not a drop-in replacement for existing 3-channel ONNX/Triton/ReID deployments. Exported alpha-mode ONNX accepts **`[B,4,H,W]`**. Old retrieval references must be re-embedded/reindexed; do not mix 3-channel and 4-channel model embeddings. The old classifier project is unchanged.

## Setup

```bash
cd sku-reid-alpha
uv sync --extra annoy --extra onnx  # or pip install -e '.[annoy,onnx]'
```

### Data: use ORIGINAL RGBA cutouts (direct folder loading recommended)

Expected folder organization:

```text
raw_cutouts/
  tea_one/0001.png
  tea_one/0002.png
  pasta_two/0001.png
  pasta_two/0002.png
```

Alpha must come from your segmentation mask, not RGB intensity. The old **pre-letterboxed RGB** images / JPGs are NOT valid for alpha mode, as alpha has already been destroyed. **For the new ArcFace-only configurations you can set `data.root: raw_cutouts` directly without importing or building a manifest.** An optional import-based workflow for older configurations follows:

```bash
sku-import-cutouts \
  --cutouts raw_cutouts \
  --combined-root data/alpha_cutouts \
  --manifest data/alpha_cutouts/manifest.csv \
  --no-preprocess --alpha-background original \
  --val-fraction 0.20
```

`--no-preprocess --alpha-background original` is *critical*: the import code copies RGBA image bytes instead of compositing/letterboxing them. If your segmentation is a separate mask, create RGBA using `image.convert('RGBA').putalpha(mask)` and store lossless PNGs. Do not estimate a mask by thresholding black, because that would delete black SKU pixels.

The CSV has absolute image paths; if you move datasets, re-import. The model requires images to have alpha (`require_alpha: true`) and errors rather than silently treating dark packaging as transparency. Genuine fully opaque RGBA cutouts also work; their entire crop is foreground.

### Training

```bash
sku-train --config configs/resnet50_alpha_camera_v4.yaml
```

Default: `resnet50`, `bnneck`, masked pooling, ArcFace + mild SupCon + auxiliary CE, 256px, PK=8x4, 30 epochs, target/gallery validation. Edit to suit dataset and VRAM. We copied the actual augmentation settings from the classifier's `fastvit_t8_ce_camera_shadows_v4_baseline.yaml` and removed the *black-intensity heuristic*: visibility always comes from the alpha channel. Its `padding_min_px: 0` / `padding_max_px: 16` randomly varies padding during training; gallery/query validation uses fixed letterboxing (`preprocessing.padding_px: 0`). For fixed 16px gallery/query input, set preprocessing.padding_px to 16.

Train defaults to *only custom segmented cutouts*; no shelf RGB images or retail datasets are automatically included. `unseen_evaluation` is off in the provided starter YAML; set it on for true unseen-identity tests. If your dataset has fewer than 8 identities, reduce `identities_per_batch`. For small batches/memory use `eval_batch_size: 16`, `workers: 0`.

### Retrieval / parity / ONNX

```bash
sku-inference-check --checkpoint runs/resnet50_alpha_camera_v4/best.pt \
  --image raw_cutouts/tea_one/0001.png --output-prefix artifacts/tea --device cpu

sku-export-onnx --checkpoint runs/resnet50_alpha_camera_v4/best.pt \
  --output artifacts/reid_alpha.onnx --opset 18 --dynamic-batch

sku-annoy build --help
sku-pipeline-eval --help
```

Check the actual checkpoint filename produced in your `runs/` directory rather than assuming `best.pt`; the original trainer may use a different name (e.g., `best.pt` vs `best.ckpt`). Both `sku-inference-check` and `sku-export-onnx` read the alpha input contract from the checkpoint. ONNX JSON includes `input_channels: 4` and `input_channel_layout`. Input channel 3 must be the *source segmentation alpha*, **not a guessed threshold**. Be sure that your inference wrapper feeds normalized-RGB-times-alpha and alpha in precisely the same layout. Both sides of the Annoy gallery/query retrieval use it automatically through the checkpoint.

### Segmenting shelf scenes

If a YOLO model gives an RGB crop and a binary/soft pixel mask, convert to RGBA in the crop coordinate system:

```python
from PIL import Image
rgb_crop = Image.open('crop.png').convert('RGB')
mask = Image.open('crop_mask.png').convert('L')  # 0 = absent, 255 = present
assert mask.size == rgb_crop.size
rgba = rgb_crop.convert('RGBA')
rgba.putalpha(mask)
rgba.save('crop_rgba.png')
```

To process a query directly, `sku-inference-check` produces a correct `[1,4,H,W]` input `.npy` for parity debugging. `sku-yolo-gt-eval` now constructs ground-truth RGBA polygon crops rather than black RGB polygon crops. The separate runtime inference-stack was **not modified** here; that integration needs to accept four channels and forward the mask.

### Compatibility and supported encoders

**Current implementation:** ResNet50/101/152, Swin Tiny/Small/Base/Large, ConvNeXt/V2, RepViT, FastViT, CAFormer, EfficientViT all have alpha/RGB ArcFace-only configs and direct BNNeck. The model tests spatial alpha pooling with NCHW/NHWC maps; backbone-specific pretrained models must be verified on hardware. See [DIRECT_CUTOUTS_RGB_AND_LARGE_BACKBONES.md](DIRECT_CUTOUTS_RGB_AND_LARGE_BACKBONES.md). The legacy notes below refer to the first alpha prototype.

- Alpha mode currently requires **4D NCHW** `timm` spatial features (`forward_features`). **ResNet50/ResNet18** are the intended configurations, and ConvNeXt should work if timm reports NCHW feature maps. The encoder raises a clear error when an unsupported feature format is returned. RADIO and MobileCLIP are not supported in this mode.
- Original ReID configs retain three-channel behavior. Choose `model.mask_pooling: true` **and** `data.preprocessing.mask_mode: alpha` together.
- Classifier's original `augment.py` is vendored as `src/sku_reid/classifier_augment.py` with only an optional RGBA output path added. Existing classifier-specific transforms are not made dependent on the classifier repo being installed.
- No confidence thresholds are pre-calibrated: re-check similarities, margins, Annoy distances, and realistic YOLO-query retrieval on the new embeddings.

### Limitations

We could not install `timm` in the offline test environment, so we have not run a full timm training epoch or verified exported ONNX in TensorRT. Core alpha pipelines and tests are executable without pretrained weight downloads. Performance on *black packages* is a hypothesis to evaluate with black/dark SKUs and occlusion stress tests; there is no benchmark result claimed here.

### Alpha-aware, ArcFace-only, no-validation backbone variants

See [ARCFACE_ONLY_NO_VALIDATION.md](ARCFACE_ONLY_NO_VALIDATION.md). New
ConvNeXt, ConvNeXtV2, Swin, RepViT, FastViT, CAFormer and EfficientViT
training-only configs use **direct BNNeck** after alpha-weighted pooling;
RADIO keeps its projection head. Checkpoint selection uses training ArcFace
loss; no validation split or classifier loss is required.
