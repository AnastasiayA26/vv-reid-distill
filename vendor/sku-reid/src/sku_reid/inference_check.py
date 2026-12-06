"""Produce reference inference artifacts to debug deployment preprocessing.

Compare the dumped .input.npy and .embedding.npy against input tensors and
embeddings inside the actual SKU ReID pipeline (ONNX / TensorRT / Triton).
This tests the *same* image and eliminates recall/dataset ambiguity.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision import transforms as T

from .models import SKUEncoder, encoder_from_checkpoint, load_encoder_state
from .preprocessing import composite_alpha_black, preprocess_cutout
from .alpha_transforms import pack_rgb_alpha, letterbox_rgba, to_clean_rgba
from .train import resolve_device


def prepare_image(image: Image.Image, data_cfg: dict, already_preprocessed: bool = False):
    size = int(data_cfg.get('image_size', 224))
    mean = data_cfg.get('mean', [0.485, 0.456, 0.406])
    std = data_cfg.get('std', [0.229, 0.224, 0.225])
    if (data_cfg.get('preprocessing') or {}).get('mask_mode') == 'alpha':
        if already_preprocessed:
            raise ValueError('Alpha-aware models require original RGBA cutouts; preprocessed RGB inputs are invalid')
        pre = data_cfg.get('preprocessing') or {}
        rgba = to_clean_rgba(image, require_alpha=bool(pre.get('require_alpha', True)))
        rgba = letterbox_rgba(rgba, size, int(pre.get('padding_px', 0)))
        tensor = pack_rgb_alpha(rgba, mean, std)[None]
        preview = Image.new('RGBA', rgba.size, (0, 0, 0, 255))
        preview.alpha_composite(rgba)
        return preview.convert('RGB'), tensor
    if already_preprocessed:
        processed = composite_alpha_black(image)
        if processed.size != (size, size):
            raise ValueError(f'Already-preprocessed input must be {size}x{size}; got {processed.size}')
    else:
        processed = preprocess_cutout(image, size, data_cfg.get('preprocessing'))
    tensor = T.Normalize(mean, std)(T.ToTensor()(processed))[None]
    return processed, tensor


def compare_array(reference: np.ndarray, other: np.ndarray, label: str) -> dict:
    other = np.asarray(other, dtype=np.float32)
    if other.shape != reference.shape:
        raise ValueError(f'{label}: shape mismatch expected {reference.shape}, got {other.shape}')
    error = abs(other - reference)
    a = other.reshape(-1)
    b = reference.reshape(-1)
    cosine = float(np.dot(a, b) / max(1e-12, np.linalg.norm(a) * np.linalg.norm(b)))
    return {'shape': list(reference.shape), 'max_abs_error': float(error.max()),
            'mean_abs_error': float(error.mean()), 'cosine_similarity': cosine}


def main():
    p = argparse.ArgumentParser(description='Dump exact PyTorch SKU cutout input and embedding for deployment parity')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--image', type=Path, required=True, help='One original or already-preprocessed SKU cutout')
    p.add_argument('--output-prefix', type=Path, default=Path('artifacts/reid_reference'))
    p.add_argument('--already-preprocessed', action='store_true', help='For an already-letterboxed 224x224 custom import')
    p.add_argument('--compare-input', type=Path, help='Numpy float32 NCHW input dumped from deployment pipeline')
    p.add_argument('--compare-embedding', type=Path, help='Numpy final embedding dumped from deployment pipeline')
    p.add_argument('--onnx', type=Path, help='Optional ONNX model for PyTorch vs ONNX parity')
    p.add_argument('--device', default='cpu')
    a = p.parse_args()
    ckpt = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
    model = encoder_from_checkpoint(ckpt)
    load_encoder_state(model, ckpt['model'])
    device = resolve_device(a.device)
    model = model.to(device).eval()
    dcfg = ckpt.get('config', {}).get('data', {})
    with Image.open(a.image) as original:
        preview, input_tensor = prepare_image(original, dcfg, a.already_preprocessed)
    with torch.inference_mode():
        emb = model(input_tensor.to(device)).float().cpu().numpy()
    norm = np.linalg.norm(emb, axis=1, keepdims=True)
    emb = emb / np.clip(norm, 1e-12, None)
    input_np = input_tensor.numpy().astype(np.float32)
    a.output_prefix.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(a.output_prefix) + '.input.npy', input_np)
    np.save(str(a.output_prefix) + '.embedding.npy', emb)
    preview.save(str(a.output_prefix) + '.preview.png')
    report = {
        'checkpoint': str(a.checkpoint), 'image': str(a.image),
        'preprocessing': {'image_size': dcfg.get('image_size', 224),
                          'letterbox': dcfg.get('preprocessing'),
                          'mean': dcfg.get('mean', [0.485, 0.456, 0.406]),
                          'std': dcfg.get('std', [0.229, 0.224, 0.225]),
                          'channel_order': 'RGB', 'tensor_layout': 'NCHW', 'tensor_scale': 'float32, normalized'},
        'embedding_dimension': emb.shape[1], 'embedding_norm': float(np.linalg.norm(emb)),
    }
    if a.compare_input:
        report['input_parity'] = compare_array(input_np, np.load(a.compare_input), 'input')
    if a.compare_embedding:
        other = np.load(a.compare_embedding)
        other = np.asarray(other, dtype=np.float32).reshape(emb.shape)
        report['embedding_parity'] = compare_array(emb, other, 'embedding')
    if a.onnx:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError('ONNX parity requires `uv sync --extra onnx`') from exc
        sess = ort.InferenceSession(str(a.onnx), providers=['CPUExecutionProvider'])
        onnx_emb = sess.run(None, {sess.get_inputs()[0].name: input_np})[0]
        report['onnx_vs_pytorch'] = compare_array(emb, onnx_emb, 'ONNX output')
    path = Path(str(a.output_prefix) + '.json')
    path.write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps(report, indent=2))
    print(f'Reference input, embedding, preview and JSON: {a.output_prefix}.*')


if __name__ == '__main__':
    main()
