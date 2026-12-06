See [automatically downloaded ground-truth datasets](AUTOMATIC_RETAIL_DATASETS.md).

# Strict SKU ReID: cutouts or original ground-truth masks only

**Permitted sources only:**

| `source` | Input | How prepared |
|---|---|---|
| `custom` | Your already extracted SKU cutouts | Alpha is composited onto black; no new crop or segmentation |
| `d2s` | MVTec D2S original segmentation | Use official masks to extract the product onto black |
| `grocery` | Grocery Store original images plus published binary masks | Use the masks to extract packaged products onto black |
| `aicity` | AI City Challenge Track 4 synthetic images and corresponding `_seg.jpg` masks | Use the provided **ground-truth masks** and filename product IDs |

No RP2K, RPC, ShelfWise, rectangular crops, predicted/YOLO masks, or pseudo labels in the strict workflow. This is enforced by the YAML `source_allowlist`, `require_masked` check and `sku-retail merge-masked` validator. **A source that doesn't provide real masks or pre-existing cutouts is excluded.**

Note: D2S and Grocery Store identities are not necessarily individual GTIN/SKU barcodes; some classes are fine-grained categories. AI City Track 4 labels distinguish the synthetic product objects in the challenge. Keep all source IDs namespaced; do not automatically merge products across datasets by name.

## Install and access datasets

```bash
uv sync --extra masks --extra retail --extra annoy
sku-retail auto --datasets grocery hope aicity --accept-ai-city-terms --cutouts cutouts
```

AI City is fetched from the current public official Drive link with `--accept-ai-city-terms`. D2S is a separately licensed manual source. See AUTOMATIC_RETAIL_DATASETS.md.

- MVTec D2S: https://www.mvtec.com/research-teaching/datasets/mvtec-d2s — extract official images and COCO annotations under `data/raw/d2s`.
- Grocery: the command downloads the GroceryStoreDataset image repository and the published segmentation-mask archive from https://zenodo.org/records/15581100.
- AI City Track 4: https://www.aicitychallenge.org/2023-data-and-evaluation/ — after accepting the data terms, extract the synthetic images **together with their paired masks** anywhere under `data/raw/aicity`.

AI City file pairs (same directory):

```text
data/raw/aicity/Auto-retail-syndata-release/
  00001_697.jpg
  00001_697_seg.jpg
  00002_404.jpg
  00002_404_seg.jpg
```

The AI City converter accepts nested directories and JPG/PNG/WEBP mask variants. It rejects missing/mismatched/degenerate masks rather than substituting rectangular crops. The five-digit filename prefix is the product identity (`aicity::00001`). Validation images are deterministically split by image filename; not copied from a training image.

## Extract black-background product crops

```bash
sku-retail prepare --dataset d2s --raw-root data/raw \
  --output-manifest data/masked/d2s_manifest.csv --padding 0
sku-retail prepare --dataset grocery --raw-root data/raw \
  --output-manifest data/masked/grocery_manifest.csv --padding 0
sku-retail prepare --dataset aicity --raw-root data/raw \
  --output-manifest data/masked/aicity_manifest.csv --padding 0 --val-fraction 0.10
```

Optionally cap AI City images per product using `--max-per-sku 300`; default zero means no limit. Crop content outside the provided instance masks becomes pure black RGB.

## Import your already-segmented SKU cutouts (preprocess + 80/20 split)

The source images are **already SKU cutouts**. No YOLO, segmentation, bounding-box extraction, or foreground-color thresholding is run.

```text
cutouts/
  cola_zero_330/
    front.png
    side.png
  cola_original_330/
    front.png
    side.png
```

Run with the model config so import always matches the encoder's exact square size and border:

```bash
sku-import-cutouts --cutouts cutouts \
  --combined-root data/masked \
  --manifest data/masked/custom_manifest.csv \
  --config configs/resnet50_cutouts_only.yaml \
  --val-fraction 0.20 --seed 42
```

**Default import behavior** (without `--config`): 224×224 RGB PNG; alpha blended onto **black**; original aspect ratio preserved; minimum **16px black border**; deterministic per-SKU **80% train / 20% val**. All output images are physically resized and letterboxed, not just marked for later preprocessing. The source cutouts are unchanged. Use `--image-size 256 --padding-px 16` to change dimensions explicitly, but then your model config must match. Use `--no-preprocess` for legacy alpha-fill-and-copy mode; this is not the recommended workflow.

- SKUs with **one** cutout stay train-only, since a held-out view cannot be created.
- SKUs with 2–9 samples usually get one val image; **val-only nearest-neighbor Recall@1 cannot measure same-SKU retrieval** for classes with only one val image. For realistic evaluation, build a gallery from train and query it with val (`sku-annoy build` / `sku-annoy eval` below) or provide a separate real-camera validation gallery.
- The split is deterministic by `--seed`, SKU name and relative filename, independent of traversal order. It is **image-level**, not video/session-level: near-duplicate frames should be grouped/split upstream to prevent inflated validation metrics.
- Re-importing updates the original imported rows and the train/val split without appending duplicates.

The importer saves the source content rectangle in the manifest (`preprocess_box`). The data loader **skips double letterboxing at validation/Annoy inference**. During training it removes only the known imported canvas padding, applies your configured augmentations, and letterboxes once. It checks the saved size/padding against the YAML and fails immediately on a mismatch.

For alternative flat layouts, use `--mapping-csv mapping.csv` with `path,sku_id` columns. Other available flags: `--split train|val` (force an entire import to one split), `--val-fraction 0` (disable automatic validation split), `--seed`.

## Strict combine and train

```bash
sku-retail merge-masked --inputs \
  data/masked/d2s_manifest.csv \
  data/masked/grocery_manifest.csv \
  data/masked/aicity_manifest.csv \
  data/masked/custom_manifest.csv \
  --output data/masked/combined_manifest.csv

sku-retail preview --manifest data/masked/combined_manifest.csv \
  --output data/masked/preview.jpg
sku-preprocess --config configs/resnet50_cutouts_only.yaml \
  --input cutouts/cola_zero_330/front.png \
  --output data/masked/preview_reid_input.png

sku-train --config configs/resnet50_cutouts_only.yaml
# Or resume from old encoder weights without old ArcFace proxies:
# sku-train --config configs/resnet50_cutouts_only_ft.yaml
```

Omit absent source manifests from `--inputs`. You must have non-empty training and validation splits. The public validation split measures *within-dataset* retrieval, not external real-camera transfer. Set `data.validation_manifest` to a held-out target-camera validation manifest to select deployment checkpoints from the target domain. Ensure the held-out queries and gallery images aren't training duplicates, or near-identical frames.

All `*_cutouts_only*.yaml` and `*_masked_ft.yaml` files enforce:

```yaml
data:
  source_allowlist: [custom, d2s, grocery, aicity, hope]
  require_masked: true
  preprocessing:
    mode: letterbox
    padding_px: 16
    background: black
```

For a 224px model input, the **entire existing image** is aspect-ratio fitted inside a maximum 192×192 region with at least 16 black pixels on each side. Existing black margins in cutouts are preserved. This does not guarantee exactly 16 pixels from foreground to border if your images contain internal black borders. ImageNet-normalization then follows for ResNet and ConvNeXt, using checkpoint-compatible mean/std.

## Optional Annoy post-training index and evaluation

Annoy does **not** require its own training loss. Build the index from gallery cutouts using the selected encoder checkpoint, then compare retrieval on separate query cutouts:

```bash
uv sync --extra annoy
sku-annoy build \
  --checkpoint runs/resnet50_cutouts_only/best.pt \
  --manifest data/masked/combined_manifest.csv --split train \
  --output artifacts/sku.ann --trees 50
sku-annoy eval \
  --checkpoint runs/resnet50_cutouts_only/best.pt \
  --index artifacts/sku.ann \
  --manifest data/masked/combined_manifest.csv --split val \
  --exact-comparison --search-k 5000
```

The outputs include an Annoy index, labeled gallery metadata JSON, and gallery embedding `.npy`. Annoy uses angular distance on L2-normalized embeddings. The diagnostic reports known-identity Recall@1 and optional agreement with exact cosine search. Tune the cosine rejection threshold using real *known and unknown* product queries; no universal threshold is assumed.

Test the Annoy index only after you have a representative validation dataset. Higher `num_trees` and `search_k` improve search accuracy but increase index size/build/query cost.

## Low-resolution augmentation

The masked/cutouts-only model YAMLs have a **training-only** downscale/upscale
augmentation. This helps the encoder handle small or blurry detections without
changing any stored custom SKU cutouts or generated GT-masked crops:

```yaml
data:
  augmentation:
    downscale_p: 0.40
    downscale_min_factor: 0.35
    downscale_max_factor: 0.80
    downscale_upsample: bilinear
```

On a 224×224 input letterboxed with 16px black padding, this reduces the 192×192
inner canvas to approximately 67–154 pixels per side and then scales it back to
192×192. Padding remains solid black. Validation and inference always use the
original deterministic preprocessing. Use `downscale_p: 0` to disable.
