from __future__ import annotations

import argparse
from pathlib import Path
import json
import torch
from .models import SKUEncoder, RADIO_MODELS, encoder_from_checkpoint, load_encoder_state
from .preprocessing import normalize_preprocessing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--image-size", type=int, default=None)
    ap.add_argument("--opset", type=int, default=18)
    ap.add_argument("--dynamic-batch", action="store_true")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if ckpt['model_name'] in RADIO_MODELS:
        raise RuntimeError('RADIO ONNX export is not yet validated. '
                           'Use PyTorch for inference and Annoy index generation.')
    model = encoder_from_checkpoint(ckpt)
    load_encoder_state(model, ckpt['model'])
    model.eval()
    size = args.image_size or int(ckpt.get("config", {}).get("data", {}).get("image_size", 224))
    mask_enabled = bool(ckpt.get('config', {}).get('model', {}).get('mask_pooling', False))
    x = torch.zeros(1, 4 if mask_enabled else 3, size, size)
    if mask_enabled:
        x[:, 3] = 1.0
    args.output.parent.mkdir(parents=True, exist_ok=True)
    dynamic_axes = {"images": {0: "batch"}, "embeddings": {0: "batch"}} if args.dynamic_batch else None
    torch.onnx.export(
        model,
        x,
        str(args.output),
        input_names=["images"],
        output_names=["embeddings"],
        opset_version=args.opset,
        dynamic_axes=dynamic_axes,
        do_constant_folding=True,
    )
    dcfg = ckpt.get("config", {}).get("data", {})
    preprocessing = normalize_preprocessing(dcfg.get("preprocessing"), size)
    meta = {
        "model": ckpt["model_name"],
        "embedding_dim": ckpt["embedding_dim"],
        "image_size": size,
        "mean": dcfg.get("mean", [0.485, 0.456, 0.406]),
        "std": dcfg.get("std", [0.229, 0.224, 0.225]),
        "preprocessing": preprocessing,
        "input_color_order": "RGB" if not mask_enabled else "RGB+alpha",
        "input_channels": 4 if mask_enabled else 3,
        "mask_pooling": mask_enabled,
        "input_channel_layout": ("RGB normalized * alpha, alpha in [0,1]" if mask_enabled else "RGB normalized"),
        "input_description": (
            "RGBA segmented cutout; normalized RGB times alpha + separate alpha mask, exact alpha-weighted spatial pooling"
            if mask_enabled else (
                "Pre-segmented SKU cutout, letterboxed to black square with output-space padding, RGB normalized"
                if preprocessing['mode'] == 'letterbox'
                else "RGB crop resized directly to square, then normalized")
        ),
        "output_normalized": True,
        "similarity": "cosine / inner product",
    }
    meta_path = args.output.with_suffix(".json")
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Exported {args.output}")
    print(f"Wrote preprocessing metadata {meta_path}")
    print("TensorRT example: trtexec --onnx=%s --saveEngine=%s --fp16" % (args.output, args.output.with_suffix('.engine')))

if __name__ == "__main__":
    main()
