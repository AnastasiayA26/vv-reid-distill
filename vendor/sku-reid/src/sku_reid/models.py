from __future__ import annotations

import torch
from contextlib import nullcontext
from torch import nn
import torch.nn.functional as F
import timm

MODEL_NAMES = {
    "fastvit_t8": "fastvit_t8.apple_in1k",
    "fastvit_sa24": "fastvit_sa24.apple_in1k",
    "repvit_m1_1": "repvit_m1_1.dist_300e_in1k",
    "repvit_m1_5": "repvit_m1_5.dist_450e_in1k",
    "mobileclip2_s0": "fastvit_mci0.apple_mclip2_dfndr2b",
    "resnet18": "resnet18.a1_in1k",
    "resnet50": "resnet50.a1_in1k",
    "resnet101": "resnet101.a1_in1k",
    "resnet152": "resnet152.a1_in1k",
    "caformer_s18": "caformer_s18.sail_in22k_ft_in1k",
    "convnextv2_tiny": "convnextv2_tiny.fcmae_ft_in1k",
    "convnext_tiny": "convnext_tiny.fb_in22k_ft_in1k",
    "efficientnetv2_s": "tf_efficientnetv2_s.in21k_ft_in1k",
    "swin_tiny": "swin_tiny_patch4_window7_224.ms_in1k",
    "swin_small": "swin_small_patch4_window7_224.ms_in1k",
    "swin_base": "swin_base_patch4_window7_224.ms_in22k_ft_in1k",
    "swin_large": "swin_large_patch4_window7_224.ms_in22k_ft_in1k",
    "efficientvit_m0": "efficientvit_m0.r224_in1k",
    "efficientvit_m2": "efficientvit_m2.r224_in1k",
    "efficientvit_m3": "efficientvit_m3.r224_in1k",
}

RADIO_MODELS = {
    'cradio_v3_b': ('c-radio_v3-b', 'nvidia/C-RADIOv3-B'),
    'cradio_v4_so400m': ('c-radio_v4-so400m', 'nvidia/C-RADIOv4-SO400M'),
    'cradio_v4_h': ('c-radio_v4-h', 'nvidia/C-RADIOv4-H'),
}

MODEL_PROBE_SIZES = {
    "fastvit_t8": 256,
    "fastvit_sa24": 256,
    "repvit_m1_1": 224,
    "repvit_m1_5": 224,
    "mobileclip2_s0": 256,
    "resnet18": 224,
    "resnet50": 224,
    "resnet101": 224,
    "resnet152": 224,
    "caformer_s18": 224,
    "convnextv2_tiny": 224,
    "convnext_tiny": 224,
    "efficientnetv2_s": 300,
    "swin_tiny": 224,
    "swin_small": 224,
    "swin_base": 224,
    "swin_large": 224,
    "efficientvit_m0": 224,
    "efficientvit_m2": 224,
    "efficientvit_m3": 224,
}


class FrozenRADIOFeatures(nn.Module):
    """Frozen official C-RADIO (v3/v4) encoder with optional trainable patch pooling.

    Official TorchHub RADIO expects float RGB [0,1] (its conditioner is internal),
    returns (summary [B,C], spatial [B,T,D] or [B,D,H,W]). This wrapper never
    enables gradients on the RADIO network. It keeps the backbone in eval mode
    even when the surrounding SKU encoder is in train mode.
    """
    def __init__(self, *, version: str = 'c-radio_v3-b', repository: str = 'NVlabs/RADIO',
                 pooling: str = 'mean', mask_black: bool = False, mask_threshold: float = 0.01,
                 probe_size: int = 320, source: str = 'github', force_reload: bool = False,
                 summary_weight: float = 1.0, loader=None):
        super().__init__()
        if pooling not in ('summary', 'mean', 'gem', 'attention'):
            raise ValueError('RADIO pooling must be summary, mean, gem or attention')
        if not (0.0 <= mask_threshold < 1.0):
            raise ValueError('mask_threshold must be in [0, 1)')
        if source not in ('github', 'local'):
            raise ValueError('RADIO source must be github or local')
        self.pooling = pooling
        self.version = version
        self.mask_black = bool(mask_black)
        if not 0.0 <= summary_weight <= 1.0:
            raise ValueError('RADIO summary_weight must be in [0, 1]')
        self.summary_weight = float(summary_weight)
        self.mask_threshold = float(mask_threshold)
        # torch.hub runs code from the official NVIDIA repository; this is
        # explicitly opt-in via the radio model config.
        if loader is None:
            loader = torch.hub.load
        try:
            load_kwargs = dict(version=version, progress=True, source=source)
            if source == 'github':
                load_kwargs.update(skip_validation=True, trust_repo=True, force_reload=bool(force_reload))
            self.radio = loader(repository, 'radio_model', **load_kwargs)
        except ModuleNotFoundError as exc:
            raise RuntimeError('RADIO dependency missing. Install optional requirements with '
                               '`uv sync --extra radio` and use `uv run --extra radio`.') from exc
        self.radio.requires_grad_(False)
        self.radio.eval()
        self.attention = nn.Identity()
        self.gem_exponent = nn.Parameter(torch.tensor(3.0), requires_grad=(pooling == 'gem'))
        step_size = int(probe_size)
        if step_size < 16:
            raise ValueError('RADIO input_size must be at least 16')
        # v4 checkpoints can have different supported patch-size constraints.
        # Automatically align the tensor handed to the *frozen* backbone; all
        # training/evaluation/inference callers still use data.image_size.
        with torch.no_grad():
            res = self.radio.get_nearest_supported_resolution(step_size, step_size)
            if hasattr(res, 'height'):
                h, w = int(res.height), int(res.width)
            else:
                h, w = map(int, res)
            if h < 16 or w < 16:
                raise ValueError(f'RADIO resolved invalid resolution {(h, w)}')
            self.supported_size = (h, w)
            summary, patches, _ = self._encode(torch.zeros(1, 3, h, w))
            self.summary_dim = summary.shape[-1]
            self.spatial_dim = patches.shape[-1]
        if pooling == 'attention':
            self.attention = nn.Linear(self.spatial_dim, 1)
        self.output_dim = int(self.summary_dim) if pooling == 'summary' else int(self.summary_dim + self.spatial_dim)

    def _encode(self, images):
        # NORMALIZATION CONTRACT: caller provides RGB in [0,1], NOT ImageNet-normalized.
        # NVIDIA recommends BF16 for inference; this overrides the outer
        # FP16 training autocast around the frozen transformer when supported.
        ctx = (torch.autocast('cuda', dtype=torch.bfloat16)
               if images.device.type == 'cuda' and torch.cuda.is_bf16_supported()
               else torch.autocast('cuda', enabled=False)
               if images.device.type == 'cuda' else nullcontext())
        with ctx:
            summary, spatial = self.radio(images, feature_fmt='NCHW')
        if summary.ndim == 3:
            summary = summary.mean(dim=1)
        if summary.ndim != 2:
            raise ValueError(f'Unexpected RADIO summary shape {tuple(summary.shape)}')
        if spatial.ndim == 4:
            grid_size = tuple(int(v) for v in spatial.shape[-2:])
            spatial = spatial.flatten(2).transpose(1, 2)
        elif spatial.ndim == 3:
            grid_size = None
        else:
            raise ValueError(f'Unexpected RADIO spatial shape {tuple(spatial.shape)}')
        return summary.float(), spatial.float(), grid_size

    def train(self, mode: bool = True):
        super().train(mode)
        self.radio.eval()
        return self

    def forward(self, images, alpha: torch.Tensor | None = None):
        if alpha is not None:
            if self.mask_black:
                raise ValueError('Use alpha masks instead of RADIO mask_black for real segmented cutouts')
            if alpha.ndim != 4 or alpha.shape[1] != 1 or alpha.shape[0] != images.shape[0]:
                raise ValueError('RADIO alpha must have shape [batch,1,height,width]')
            alpha = alpha.float().clamp(0, 1)
        with torch.no_grad():
            # The official RADIO v4 example uses get_nearest_supported_resolution.
            # Resize inside the wrapper so live inputs, gallery building and
            # checkpoints all use the same resolution policy.
            if tuple(images.shape[-2:]) != self.supported_size:
                images = F.interpolate(images.float(), size=self.supported_size,
                                       mode='bilinear', align_corners=False)
                if alpha is not None:
                    alpha = F.interpolate(alpha, size=self.supported_size,
                                          mode='bilinear', align_corners=False)
            summary, spatial, grid_size = self._encode(images)
        if self.pooling == 'summary':
            return summary
        weights = None
        if alpha is not None:
            if grid_size is None:
                raise ValueError('RADIO alpha pooling requires NCHW spatial features')
            weights = F.adaptive_avg_pool2d(alpha, grid_size).flatten(1)
            if torch.any(weights.sum(dim=1) <= 0):
                raise ValueError('RADIO alpha pooling received an empty object mask')
        elif self.mask_black:
            # Legacy heuristic for RGB-only checkpoints, NEVER used by alpha configs.
            nonblack = (images.float().amax(dim=1, keepdim=True) > self.mask_threshold).float()
            if grid_size is None:
                raise ValueError('RADIO mask_black requires NCHW spatial tokens from the backbone')
            weights = F.adaptive_avg_pool2d(nonblack, grid_size).flatten(1)
            weights = weights.clamp_min(0.0)
            # All-black images produce uniform weights rather than NaNs.
            zero = weights.sum(dim=1, keepdim=True) <= 0
            weights = torch.where(zero, torch.ones_like(weights), weights)
        if self.pooling == 'attention':
            scores = self.attention(spatial).squeeze(-1).float()
            if weights is not None:
                scores = scores + weights.clamp_min(1e-6).log()
            pooled = (spatial * scores.softmax(dim=1).unsqueeze(-1)).sum(dim=1)
        elif self.pooling == 'gem':
            exponent = self.gem_exponent.clamp(1.0, 6.0)
            # Signed power pooling retains negative RADIO activations.
            signed = spatial.sign() * spatial.abs().clamp_min(1e-6).pow(exponent)
            if weights is None:
                val = signed.mean(dim=1)
            else:
                val = (signed * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True)
            pooled = val.sign() * val.abs().clamp_min(1e-6).pow(1.0 / exponent)
        else:
            if weights is None:
                pooled = spatial.mean(dim=1)
            else:
                pooled = (spatial * weights.unsqueeze(-1)).sum(dim=1) / weights.sum(dim=1, keepdim=True)
        return torch.cat([self.summary_weight * F.normalize(summary, dim=-1), F.normalize(pooled, dim=-1)], dim=-1)


class SKUEncoder(nn.Module):
    def __init__(self, model: str, embedding_dim: int = 256, pretrained: bool = True, head: str = "projection", radio: dict | None = None, mask_pooling: bool = False):
        super().__init__()
        if model not in RADIO_MODELS and model not in MODEL_NAMES:
            raise ValueError(f"Unknown model {model!r}. Choose one of: {sorted(set(MODEL_NAMES) | set(RADIO_MODELS))}")
        if head not in ("projection", "bnneck", "radio_raw"):
            raise ValueError("model.head must be projection, bnneck, or radio_raw")
        self.head = head
        self.mask_pooling = bool(mask_pooling)
        if self.mask_pooling and model == "mobileclip2_s0":
            raise ValueError("mask_pooling is not supported for MobileCLIP")
        self.model_key = model
        self.backbone_name = MODEL_NAMES.get(model, RADIO_MODELS.get(model, ('', ''))[1])
        if model in RADIO_MODELS:
            if not pretrained:
                raise ValueError('Frozen C-RADIO requires official pretrained weights (model.pretrained: true)')
            if head not in ('projection', 'radio_raw'):
                raise ValueError('Frozen C-RADIO supports model.head: projection or radio_raw')
            rcfg = radio or {}
            version = str(rcfg.get('version', RADIO_MODELS[model][0]))
            if model.startswith('cradio_v4_') and version != RADIO_MODELS[model][0]:
                raise ValueError(f'{model} expects model.radio.version={RADIO_MODELS[model][0]!r}; got {version!r}')
            self.radio_background_fill = float(rcfg.get('background_fill', 0.5))
            if not 0 <= self.radio_background_fill <= 1:
                raise ValueError('model.radio.background_fill must be in [0, 1]')
            self.backbone = FrozenRADIOFeatures(
                version=rcfg.get('version', RADIO_MODELS[model][0]),
                repository=rcfg.get('repository', 'NVlabs/RADIO'),
                pooling=rcfg.get('pooling', 'mean'),
                mask_black=bool(rcfg.get('mask_black', False)),
                mask_threshold=float(rcfg.get('mask_threshold', 0.01)),
                summary_weight=float(rcfg.get('summary_weight', 1.0)),
                probe_size=int(rcfg.get('input_size', 320)),
                source=rcfg.get('source', 'github'),
                force_reload=bool(rcfg.get('force_reload', False)),
            )
            dim = self.backbone.output_dim
            if head == 'radio_raw':
                self.embedding = nn.Identity()
                self.bn = nn.Identity()
                self.embedding_dim = int(dim)
                return
            hidden = int(rcfg.get('head_hidden_dim', 1024))
            dropout = float(rcfg.get('head_dropout', 0.1))
            self.embedding = nn.Sequential(
                nn.LayerNorm(dim), nn.Linear(dim, hidden), nn.GELU(),
                nn.Dropout(dropout), nn.Linear(hidden, embedding_dim, bias=False),
            )
            self.bn = nn.BatchNorm1d(embedding_dim)
            self.embedding_dim = int(embedding_dim)
            return
        if head == 'radio_raw':
            raise ValueError('radio_raw head is only supported by C-RADIO')
        # MobileCLIP2's final 512-D head is a contrastive projection, not an ImageNet classifier.
        # Keep it. For ImageNet backbones, strip the classification layer.
        if model == "mobileclip2_s0":
            self.backbone = timm.create_model(self.backbone_name, pretrained=pretrained)
        else:
            self.backbone = timm.create_model(
                self.backbone_name,
                pretrained=pretrained,
                num_classes=0,
                global_pool="avg",
            )
        probe_size = MODEL_PROBE_SIZES[model]
        # Probe in eval mode: some fast/mobile CNN heads use BatchNorm over
        # [1,C,1,1] at image_size=224 and crash in training mode. Restore the
        # default training mode after probing; this must not update BN stats.
        was_training = self.backbone.training
        self.backbone.eval()
        try:
            with torch.no_grad():
                dummy = torch.zeros(1, 3, probe_size, probe_size)
                out = self.backbone(dummy)
                if isinstance(out, (tuple, list)):
                    out = out[0]
                if out.ndim != 2:
                    raise ValueError(f'{model}: expected pooled backbone output [B,C], got {tuple(out.shape)}')
                dim = int(out.shape[-1])
                fmap = self.backbone.forward_features(dummy) if self.mask_pooling else None
        finally:
            self.backbone.train(was_training)
        if self.mask_pooling:
            if not isinstance(fmap, torch.Tensor):
                raise ValueError(f'{model}: mask_pooling requires a tensor-valued feature map')
            if fmap.ndim == 4 and fmap.shape[1] == dim:
                self.feature_layout = 'nchw'
            elif fmap.ndim == 4 and fmap.shape[-1] == dim:
                self.feature_layout = 'nhwc'
            elif fmap.ndim == 3 and fmap.shape[-1] == dim and int(fmap.shape[1] ** 0.5) ** 2 == fmap.shape[1]:
                self.feature_layout = 'tokens'
            else:
                raise ValueError(f'{model}: unsupported spatial feature layout {tuple(fmap.shape)} (dim={dim}). '
                                 'Use an NCHW/NHWC model or a square-grid patch-token encoder.')
        if head == "bnneck":
            # Direct BNNeck: no dimensionality-reducing projection. This uses
            # the native final-channel dimension of ConvNeXt, Swin, RepViT,
            # ResNet, FastViT, EfficientViT, etc. ArcFace owns its training-only
            # class proxies; retrieval/export retain only the BNNeck encoder.
            self.embedding = nn.Identity()
            self.bn = nn.BatchNorm1d(int(dim))
            self.embedding_dim = int(dim)
        else:
            self.embedding = nn.Linear(int(dim), embedding_dim, bias=False)
            self.bn = nn.BatchNorm1d(embedding_dim)
            self.embedding_dim = embedding_dim

    def forward(self, x: torch.Tensor, normalize: bool = True) -> torch.Tensor:
        if self.mask_pooling:
            if x.ndim != 4 or x.shape[1] != 4:
                raise ValueError('Alpha-aware encoder requires 4 channels: normalized RGB (3) plus alpha (1)')
            alpha = x[:, 3:4].float().clamp(0, 1)
            if not torch.jit.is_tracing() and not torch.onnx.is_in_onnx_export():
                if bool((alpha.sum(dim=(1, 2, 3)) <= 0).any()):
                    raise ValueError('Alpha mask has no visible pixels')
            rgb = x[:, :3]
            if self.model_key in RADIO_MODELS:
                # RADIO expects unnormalized RGB [0,1]. The dataset already
                # premultiplies RGB by alpha; retain partially transparent RGB
                # without multiplying by alpha a second time. Explicitly zero
                # alpha==0 RGB values as an extra safeguard against hidden PNG
                # pixel data passed by custom callers, then use neutral fill.
                rgb = torch.where(alpha > 0, rgb, torch.zeros_like(rgb))
                rgb = rgb + (1.0 - alpha) * self.radio_background_fill
                x = self.backbone(rgb, alpha=alpha)
            else:
                features = self.backbone.forward_features(rgb)
                if self.feature_layout == 'nhwc':
                    features = features.permute(0, 3, 1, 2)
                elif self.feature_layout == 'tokens':
                    batch, count, channels = features.shape
                    side = int(count ** 0.5)
                    features = features.transpose(1, 2).reshape(batch, channels, side, side)
                if features.ndim != 4:
                    raise ValueError('Mask pooling requires NCHW, NHWC, or square-grid patch features')
                weights = F.adaptive_avg_pool2d(alpha, features.shape[-2:]).to(features.dtype)
                x = (features * weights).sum(dim=(2, 3)) / weights.sum(dim=(2, 3)).clamp_min(1e-6)
        else:
            if x.ndim != 4 or x.shape[1] != 3:
                raise ValueError('Legacy encoder requires 3-channel RGB input')
            x = self.backbone(x)
        x = self.embedding(x)
        x = self.bn(x)
        return F.normalize(x, dim=-1) if normalize else x


def encoder_from_checkpoint(ckpt: dict) -> SKUEncoder:
    """Reconstruct old and new embedding heads for export/evaluation/inference."""
    config = ckpt.get("config") or {}
    model_cfg = config.get("model") or {}
    head = str(ckpt.get("model_head", model_cfg.get("head", "projection")))
    return SKUEncoder(
        ckpt["model_name"], int(ckpt["embedding_dim"]),
        pretrained=ckpt["model_name"] in RADIO_MODELS, head=head,
        radio=model_cfg.get('radio'), mask_pooling=bool(model_cfg.get('mask_pooling', False)),
    )


def encoder_state_for_checkpoint(model: SKUEncoder) -> dict:
    """Store trainable RADIO head; reload frozen official RADIO weights from cache."""
    state = model.state_dict()
    if getattr(model, 'model_key', None) in RADIO_MODELS:
        return {k: v for k, v in state.items() if not k.startswith('backbone.radio.')}
    return state


def load_encoder_state(model: SKUEncoder, state: dict):
    """Strictly check every trained parameter; frozen RADIO comes from NVIDIA."""
    if getattr(model, 'model_key', None) not in RADIO_MODELS:
        model.load_state_dict(state, strict=True)
        return
    result = model.load_state_dict(state, strict=False)
    unexpected = result.unexpected_keys
    bad_missing = [k for k in result.missing_keys if not k.startswith('backbone.radio.')]
    if unexpected or bad_missing:
        raise RuntimeError(f'RADIO checkpoint incompatible: missing={bad_missing}, unexpected={unexpected}')
