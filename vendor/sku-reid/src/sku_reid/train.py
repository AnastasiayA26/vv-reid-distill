from __future__ import annotations

import argparse
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import ManifestDataset, PKBatchSampler
from .losses import ArcFaceLoss, SoftTripleLoss, SupConLoss, AngularNegativeSeparationLoss, AngularPairwiseSeparationLoss, AnnoyPositiveCompactnessLoss, CosinePullPushLoss
from .metrics import retrieval_metrics
from .models import SKUEncoder, RADIO_MODELS, encoder_state_for_checkpoint, load_encoder_state
from .utils import load_yaml, save_json, seed_everything
from .unseen_split import select_unseen_skus, save_unseen_split, make_unseen_sets, evaluate_unseen
from .episodic_validation import (load_identity_table, choose_holdout_skus,
                                  make_episodic_loaders, evaluate_episodic_arcface_loss,
                                  evaluate_episodic_softtriple_loss)


def autocast_ctx(device, amp):
    if not amp:
        return nullcontext()
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return nullcontext()


def resolve_device(requested: str | None) -> torch.device:
    requested = str(requested or "auto").lower()
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"

    if requested.startswith("cuda"):
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDA was requested by the config, but PyTorch cannot access a CUDA GPU.\n"
                f"torch={torch.__version__}, torch.version.cuda={torch.version.cuda!r}, "
                f"cuda_available={torch.cuda.is_available()}.\n"
                "If running in Docker, start the container with --gpus all and ensure "
                "NVIDIA Container Toolkit is installed on the host. Also verify that the "
                "installed PyTorch build is CUDA-enabled. Run `sku-cuda-check` for details."
            )
        dev = torch.device(requested)
        # Force CUDA context initialization now, so failures happen before dataset/model setup.
        torch.empty(1, device=dev)
        return dev

    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError(f"Unsupported device {requested!r}; use cuda, cuda:N, cpu, or auto")


def print_device_info(device: torch.device) -> None:
    print(f"[device] requested/resolved: {device}")
    print(f"[device] torch: {torch.__version__}")
    print(f"[device] torch CUDA runtime: {torch.version.cuda}")
    print(f"[device] CUDA available: {torch.cuda.is_available()}")
    if device.type == "cuda":
        idx = device.index if device.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        print(f"[device] GPU {idx}: {props.name}")
        print(f"[device] VRAM: {props.total_memory / (1024 ** 3):.2f} GiB")
        # Good defaults for fixed-size image training on NVIDIA GPUs.
        torch.backends.cudnn.benchmark = True
        if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
            torch.backends.cuda.matmul.allow_tf32 = True
        if hasattr(torch.backends.cudnn, "allow_tf32"):
            torch.backends.cudnn.allow_tf32 = True


@torch.inference_mode()
def collect_embeddings(model, loader, device):
    model.eval()
    embs, ids = [], []
    for images, _, _, sku_ids in tqdm(loader, desc="val", leave=False):
        images = images.to(device, non_blocking=True)
        z = model(images).float().cpu().numpy()
        embs.append(z)
        ids.extend(sku_ids)
    return np.concatenate(embs), np.asarray(ids)


@torch.no_grad()
def evaluate_arcface_loss(model, criterion: ArcFaceLoss, loader, device, class_to_idx: dict,
                          amp: bool = False) -> float:
    """Compute sample-weighted held-out ArcFace loss using TRAIN identity proxies.

    Dataset-local val labels can differ from train labels when some classes
    have no validation images, so map SKU IDs through the training identity map.
    """
    model.eval()
    criterion.eval()
    total, n_samples = 0.0, 0
    for images, _, _, sku_ids in tqdm(loader, desc='val ArcFace', leave=False):
        try:
            labels = torch.tensor([class_to_idx[str(sku)] for sku in sku_ids],
                                  dtype=torch.long, device=device)
        except KeyError as exc:
            raise ValueError(
                f'Validation SKU {exc.args[0]!r} has no training ArcFace proxy; '
                'validation identities must also appear in training') from exc
        images = images.to(device, non_blocking=True)
        with autocast_ctx(device, amp):
            loss = criterion(model(images), labels)
        total += float(loss.detach()) * len(sku_ids)
        n_samples += len(sku_ids)
    if n_samples == 0:
        raise ValueError('Validation split is empty; provide at least one held-out image')
    return total / n_samples


@torch.no_grad()
def evaluate_softtriple_loss(model, criterion: SoftTripleLoss, loader, device,
                             class_to_idx: dict, amp: bool = False) -> float:
    """Known-SKU loss using TRAIN SoftTriple centers and clean held-out images."""
    model.eval()
    criterion.eval()
    total, n_samples = 0.0, 0
    for images, _, _, sku_ids in tqdm(loader, desc='val SoftTriple', leave=False):
        try:
            labels = torch.tensor([class_to_idx[str(sku)] for sku in sku_ids],
                                  dtype=torch.long, device=device)
        except KeyError as exc:
            raise ValueError(
                f'Validation SKU {exc.args[0]!r} has no training SoftTriple centers') from exc
        images = images.to(device, non_blocking=True)
        with autocast_ctx(device, amp):
            loss = criterion(model(images), labels)
        total += float(loss.detach()) * len(sku_ids)
        n_samples += len(sku_ids)
    if n_samples == 0:
        raise ValueError('SoftTriple validation split is empty')
    return total / n_samples


def target_metrics_from_report(target_stats: dict) -> dict:
    """Adapt a gallery/query report to trainer metrics; reject old evaluator schemas."""
    # Keep this in sync with pipeline_eval.retrieval_report. Older report
    # versions lacked the cosine-margin metrics needed for checkpoint selection.
    keys = {
        'target_recall_at_1': 'known_recall_at_1_with_rejection',
        'target_recall_at_k': 'known_recall_at_k_without_rejection',
        'target_known_queries': 'known_queries',
        'target_unknown_queries': 'unknown_queries',
        'target_unknown_false_accept_rate': 'unknown_false_accept_rate',
        'target_mean_positive_cosine': 'known_mean_positive_cosine',
        'target_mean_nearest_negative_cosine': 'known_mean_nearest_negative_cosine',
        'target_mean_cosine_margin': 'known_mean_cosine_margin',
        'target_cosine_margin_p10': 'known_cosine_margin_p10',
    }
    missing = sorted(set(keys.values()) - set(target_stats))
    if missing:
        raise RuntimeError(
            'Incompatible SKU retrieval evaluator: missing target metric(s) '
            f'{missing}. Your src/sku_reid/pipeline_eval.py appears older than '
            'src/sku_reid/train.py. Update BOTH files from the same project '
            'release; the newer evaluator computes positive/negative cosine '
            f'and margin statistics. Available keys: {sorted(target_stats)}'
        )
    adapted = {name: target_stats[key] for name, key in keys.items()}
    for field in (
        'known_positive_annoy_distance_p50',
        'known_positive_annoy_distance_p90',
        'known_positive_annoy_distance_p95',
        'known_positive_cosine_p10',
        'known_positive_within_annoy_limit_rate',
        'known_correct_within_annoy_limit_rate',
        'known_annoy_distance_limit',
    ):
        if field in target_stats:
            adapted['target_' + field.removeprefix('known_')] = target_stats[field]
    return adapted


def train_one(config_path: Path, *, cutouts: Path | None = None):
    cfg = load_yaml(config_path)
    if cutouts is not None:
        # CLI flag overrides either source without modifying the original YAML.
        cfg['data'].pop('manifest', None)
        cfg['data']['root'] = str(cutouts)
    seed_everything(int(cfg.get("seed", 42)))
    device = resolve_device(cfg.get("device", "cuda"))
    print_device_info(device)
    out = Path(cfg.get("output_dir", "runs/sku_reid"))
    out.mkdir(parents=True, exist_ok=True)

    dcfg = cfg["data"]
    train_cfg = cfg.get('train', {})
    validation_enabled = bool(train_cfg.get('validation_enabled', True))
    validation_mode = str(train_cfg.get('validation_mode', 'retrieval')).lower()
    loss_modes = ('arcface_loss', 'episodic_arcface_loss',
                  'softtriple_loss', 'episodic_softtriple_loss')
    if validation_mode not in ('retrieval', *loss_modes):
        raise ValueError(f'train.validation_mode must be retrieval or one of {loss_modes}')
    episodic_validation = validation_enabled and validation_mode in (
        'episodic_arcface_loss', 'episodic_softtriple_loss')
    loss_only_validation = validation_enabled and validation_mode in loss_modes
    known_arcface_validation = validation_enabled and validation_mode == 'arcface_loss'
    known_softtriple_validation = validation_enabled and validation_mode == 'softtriple_loss'
    episodic_softtriple_validation = validation_enabled and validation_mode == 'episodic_softtriple_loss'
    known_loss_validation = known_arcface_validation or known_softtriple_validation
    has_root = dcfg.get('root') is not None
    has_manifest = dcfg.get('manifest') is not None
    if has_root == has_manifest:
        raise ValueError('data needs exactly one of root (cutout folders) or manifest (CSV)')
    if has_root and validation_enabled and not loss_only_validation:
        raise ValueError('data.root supports loss-only validation; choose an *_loss mode')
    if loss_only_validation:
        lcfg_check = cfg.get('loss') or {}
        expected_loss = 'softtriple' if 'softtriple' in validation_mode else 'arcface'
        if lcfg_check.get('type', '').lower() != expected_loss:
            raise ValueError(f'{validation_mode} requires loss.type: {expected_loss}')
        if expected_loss == 'arcface' and not lcfg_check.get('arcface_only', False):
            raise ValueError('ArcFace loss-only validation requires loss.arcface_only: true')
        if expected_loss == 'softtriple':
            if lcfg_check.get('arcface_only', False):
                raise ValueError('SoftTriple cannot set loss.arcface_only: true')
            if (lcfg_check.get('classifier') or {}).get('enabled', False):
                raise ValueError('SoftTriple loss-only validation cannot enable classifier CE')
            if float(lcfg_check.get('supcon_weight', 0)) != 0:
                raise ValueError('SoftTriple loss-only validation cannot enable SupCon')
            for key in ('angular_separation', 'angular_pairwise', 'annoy_positive_compactness',
                        'cosine_pull_push'):
                extra = lcfg_check.get(key) or {}
                if extra.get('enabled', False) and float(extra.get('weight', 0)) != 0:
                    raise ValueError(f'SoftTriple loss-only validation cannot enable {key}')
        disabled = [key for key in ('target_evaluation', 'unseen_evaluation', 'yolo_gt_evaluation')
                    if (cfg.get(key) or {}).get('enabled', False)]
        if disabled:
            raise ValueError(f'Loss-only validation must disable other evaluation modes: {disabled}')
        if has_root or episodic_validation:
            dcfg.setdefault('val_fraction', 0.2 if episodic_validation else 0.1)
            dcfg.setdefault('val_seed', int(cfg.get('seed', 42)))
            if not 0.0 < float(dcfg['val_fraction']) < 1.0:
                raise ValueError('Loss-only validation from cutouts needs data.val_fraction in (0, 1)')
            if known_loss_validation and dcfg.get('train_split', 'train') == 'all':
                dcfg['train_split'] = 'train'
                print('[validation] changed data.train_split=all to train for disjoint cutouts validation')
        elif dcfg.get('train_split', 'train') == 'all':
            raise ValueError('Manifest loss-only validation requires data.train_split: train, not all')
        if dcfg.get('val_split', 'val') == 'all':
            raise ValueError('Loss-only validation requires data.val_split: val, not all')
        expected_monitor = ('val_episodic_softtriple' if episodic_softtriple_validation else
                            'val_episodic_arcface' if episodic_validation else
                            'val_softtriple' if known_softtriple_validation else 'val_arcface')
        if train_cfg.get('monitor', expected_monitor) != expected_monitor:
            raise ValueError(f'{validation_mode} requires train.monitor: {expected_monitor}')
        if episodic_validation:
            if dcfg.get('val_split_unit', 'sku') != 'sku':
                raise ValueError('Episodic validation requires data.val_split_unit: sku')
            print(f'[validation] unseen SKU prototypes; lowest {expected_monitor} selects best.pt')
        else:
            print(f'[validation] known-SKU {expected_loss} loss only; lowest {expected_monitor} selects best.pt')
    if has_root and any((cfg.get(name) or {}).get('enabled', False) for name in
                        ('target_evaluation', 'unseen_evaluation', 'yolo_gt_evaluation')):
        raise ValueError('data.root is for training-only; these evaluation features require manifests')
    if not validation_enabled:
        if str((cfg.get('loss') or {}).get('type', '')).lower() != 'arcface' or not (cfg.get('loss') or {}).get('arcface_only', False):
            raise ValueError('train.validation_enabled: false requires ArcFace-only mode')
        conflicting = [key for key in ('target_evaluation', 'unseen_evaluation', 'yolo_gt_evaluation')
                       if (cfg.get(key) or {}).get('enabled', False)]
        if conflicting:
            raise ValueError(f'Training-only configs must disable these evaluations: {conflicting}')
        if train_cfg.get('monitor', 'arcface') not in ('arcface', 'loss'):
            raise ValueError('Without validation only train.monitor: arcface or loss is allowed')
        print('[validation] disabled; using training ArcFace loss (lower is better) for best.pt')
    alpha_mode = (dcfg.get('preprocessing') or {}).get('mask_mode') == 'alpha'
    if alpha_mode != bool(cfg['model'].get('mask_pooling', False)):
        raise ValueError('model.mask_pooling and data.preprocessing.mask_mode: alpha must be enabled together')
    # Reserve a separate identity-disjoint validation set BEFORE any training.
    episodic_skus = []
    if episodic_validation:
        if dcfg.get('validation_manifest') and str(dcfg['validation_manifest']) != str(dcfg.get('manifest')):
            raise ValueError('Episodic SKU validation currently requires a single manifest (support and query are split deterministically within it)')
        table = load_identity_table(cutouts_root=dcfg.get('root'),
                                    manifest=dcfg.get('manifest'),
                                    source_allowlist=dcfg.get('source_allowlist'),
                                    require_masked=bool(dcfg.get('require_masked', False)))
        episodic_skus = choose_holdout_skus(
            table, fraction=float(dcfg['val_fraction']),
            seed=int(dcfg.get('val_seed', cfg.get('seed', 42))),
            support_images=int(dcfg.get('val_support_images', 5)),
            min_train_skus=max(2, int(dcfg.get('identities_per_batch', 16))))
        print(f'[validation] held out {len(episodic_skus)} / {table.sku_id.nunique()} SKU identities, excluded from training proxies')
    # Reserve a small identity-level holdout before constructing ANY training,
    # validation, or target-domain dataset. Excluded IDs are absent from the
    # SoftTriple/ArcFace proxy table, too.
    ucfg = cfg.get('unseen_evaluation', {}) or {}
    unseen_details = None
    heldout_skus = set()
    if episodic_validation and ucfg.get('enabled', False):
        raise ValueError('Disable unseen_evaluation when using episodic_arcface_loss')
    if ucfg.get('enabled', False):
        unseen_details = select_unseen_skus(
            ucfg.get('manifest', dcfg['manifest']),
            sources=ucfg.get('sources', ['custom']),
            fraction=float(ucfg.get('fraction', 0.05)),
            seed=int(ucfg.get('seed', cfg.get('seed', 42))),
            train_split=ucfg.get('gallery_split', 'train'),
            query_split=ucfg.get('query_split', 'val'),
            require_masked=bool(dcfg.get('require_masked', False)),
            min_gallery_images=int(ucfg.get('min_gallery_images', 1)),
            min_query_images=int(ucfg.get('min_query_images', 1)),
        )
        heldout_skus = set(unseen_details['heldout_skus'])
        save_unseen_split(unseen_details, out / 'unseen_holdout.json')
        print(f'[unseen] holding out {len(heldout_skus)} of '
              f"{unseen_details['eligible_skus']} eligible SKUs "
              '(never used for training or normal validation)')
    heldout_skus.update(episodic_skus)
    if cfg['model']['name'] in RADIO_MODELS:
        raw_mean = dcfg.get('mean', [0, 0, 0])
        raw_std = dcfg.get('std', [1, 1, 1])
        if [float(z) for z in raw_mean] != [0.0] * 3 or [float(z) for z in raw_std] != [1.0] * 3:
            raise ValueError('Frozen RADIO does its own input normalization: data.mean=[0,0,0], std=[1,1,1] required')
        if int(dcfg.get('image_size', 320)) != int(cfg['model'].get('radio', {}).get('input_size', 320)):
            raise ValueError('RADIO model.radio.input_size must equal data.image_size')
    mean = dcfg.get("mean", [0.485, 0.456, 0.406])
    std = dcfg.get("std", [0.229, 0.224, 0.225])
    common = dict(
        manifest=dcfg.get('manifest'), cutouts_root=dcfg.get('root'),
        image_size=dcfg.get('image_size', 224),
        mean=mean, std=std, preprocessing=dcfg.get("preprocessing"),
        source_allowlist=dcfg.get("source_allowlist"),
        require_masked=bool(dcfg.get("require_masked", False)),
        reprocess_preprocessed=bool(dcfg.get("reprocess_preprocessed", False)),
        exclude_sku_ids=heldout_skus if heldout_skus else None,
        val_fraction=(float(dcfg.get('val_fraction', 0.0))
                      if has_root and not episodic_validation else 0.0),
        val_seed=int(dcfg.get('val_seed', cfg.get('seed', 42))),
    )
    train_ds = ManifestDataset(split=dcfg.get("train_split", "train"), train=True,
                               augmentation=dcfg.get("augmentation", {}), **common)
    if known_loss_validation or (validation_enabled and not episodic_validation):
        val_common = dict(common)
        if not has_root:
            val_common['manifest'] = dcfg.get('validation_manifest', dcfg['manifest'])
        val_common['source_allowlist'] = dcfg.get('validation_source_allowlist', dcfg.get('source_allowlist'))
        val_ds = ManifestDataset(split=dcfg.get("val_split", "val"), train=False, **val_common)
        if known_loss_validation:
            overlap = set(train_ds.df.path) & set(val_ds.df.path)
            if overlap:
                raise ValueError(f'Train/validation overlap: {len(overlap)} identical paths; '
                                 'set disjoint train/val splits')
            unknown_skus = set(val_ds.class_to_idx) - set(train_ds.class_to_idx)
            if unknown_skus:
                proxy_type = ('ArcFace proxies' if known_arcface_validation else 'SoftTriple centers')
                raise ValueError(f'{len(unknown_skus)} validation SKUs have no training {proxy_type}: '
                                 f'{sorted(unknown_skus)[:5]}. Split images within the same SKU classes.')
            print(f'[validation] train={len(train_ds):,} images; val={len(val_ds):,} images; '
                  f'classes train={len(train_ds.class_to_idx)}, val={len(val_ds.class_to_idx)}')

    # Weighted identity sampling helps prevent the huge shelf datasets from
    # crowding out the real masked/custom domain. Weights are per identity,
    # not per image, and never change the training labels.
    source_weights = dcfg.get('source_weights', {})
    class_weights = None
    if source_weights:
        class_weights = {}
        for row in train_ds.df.itertuples(index=False):
            key = train_ds.class_to_idx[str(row.sku_id)]
            weight = float(source_weights.get(str(row.source), 1.0))
            class_weights[key] = max(class_weights.get(key, 0.0), weight)
    sampler = PKBatchSampler(
        train_ds.targets,
        identities_per_batch=int(dcfg.get("identities_per_batch", 16)),
        instances_per_identity=int(dcfg.get("instances_per_identity", 4)),
        batches_per_epoch=dcfg.get("batches_per_epoch"),
        class_weights=class_weights,
    )
    workers = int(dcfg.get("workers", 8))
    train_loader = DataLoader(train_ds, batch_sampler=sampler, num_workers=workers, pin_memory=True, persistent_workers=workers > 0)
    val_loader = (DataLoader(val_ds, batch_size=int(dcfg.get("eval_batch_size", 128)),
                             shuffle=False, num_workers=workers, pin_memory=True,
                             persistent_workers=workers > 0) if validation_enabled and not episodic_validation else None)
    episodic_support = episodic_queries = None
    if episodic_validation:
        episode_common = dict(common)
        episode_common['exclude_sku_ids'] = None
        if not has_root:
            episode_common['manifest'] = dcfg.get('validation_manifest', dcfg['manifest'])
        heldout_ds = ManifestDataset(split='all', train=False,
                                    include_sku_ids=episodic_skus, **episode_common)
        common_paths = set(train_ds.df.path) & set(heldout_ds.df.path)
        if common_paths:
            raise ValueError(f'SKU holdout leakage: {len(common_paths)} paths in both train and validation')
        episodic_support, episodic_queries, split_map = make_episodic_loaders(
            heldout_ds, episodic_skus, support_images=int(dcfg.get('val_support_images', 5)),
            seed=int(dcfg.get('val_seed', cfg.get('seed', 42))),
            batch_size=int(dcfg.get('eval_batch_size', 128)), workers=workers)
        save_json({'heldout_skus': episodic_skus, 'support_query_paths': split_map,
                   'seed': int(dcfg.get('val_seed', cfg.get('seed', 42)))},
                  out / 'heldout_sku_validation_split.json')
        print(f'[validation] held-out classes={len(episodic_skus)}; support={len(episodic_support.dataset)}; query={len(episodic_queries.dataset)}')

    # Optional target-domain validation. Unlike val->val NN recall, the query
    # examples are searched against a SEPARATE, realistic reference gallery.
    # This can become the checkpoint-selection metric for deployed SKU matching.
    ecfg = cfg.get('target_evaluation', {}) or {}
    target_gallery = target_queries = None
    if ecfg.get('enabled', False):
        gd = dict(common)
        gd['manifest'] = ecfg.get('gallery_manifest', dcfg['manifest'])
        gd['source_allowlist'] = ecfg.get('gallery_sources', ['custom'])
        qd = dict(common)
        qd['manifest'] = ecfg.get('query_manifest', dcfg.get('validation_manifest', dcfg['manifest']))
        qd['source_allowlist'] = ecfg.get('query_sources', ['custom'])
        target_gallery = ManifestDataset(split=ecfg.get('gallery_split', 'train'), train=False, **gd)
        target_queries = ManifestDataset(split=ecfg.get('query_split', 'val'), train=False, **qd)
        duplicate_paths = set(target_gallery.df.path) & set(target_queries.df.path)
        if duplicate_paths:
            raise ValueError(f'target_evaluation gallery and queries share {len(duplicate_paths)} file paths')
        if not (set(target_gallery.df.sku_id) & set(target_queries.df.sku_id)):
            raise ValueError('target_evaluation has no query SKUs represented in the gallery')
        print(f'[target-eval] gallery={len(target_gallery)} query={len(target_queries)}; '
              'checkpoint selection uses target-known Recall@1')

    # Optional production-like validation on separate YOLO segmentation GT.
    # GT masks are extracted directly from polygons, without loading YOLO.
    ycfg = cfg.get('yolo_gt_evaluation', {}) or {}
    if ycfg.get('enabled', False):
        if 'dataset' not in ycfg:
            raise ValueError('yolo_gt_evaluation.dataset must be set when enabled')
        if ('gallery_manifest' in ycfg) == ('cutouts' in ycfg):
            raise ValueError('yolo_gt_evaluation requires exactly one of gallery_manifest or cutouts')
        if int(ycfg.get('every_epochs', 1)) < 1:
            raise ValueError('yolo_gt_evaluation.every_epochs must be >= 1')
        if str(cfg.get('train', {}).get('monitor', '')).startswith('yolo_gt_') and int(ycfg.get('every_epochs', 1)) != 1:
            raise ValueError('To select checkpoints on yolo_gt_* metrics, set every_epochs: 1')
    unseen_gallery = unseen_queries = unseen_distractors = None
    if unseen_details is not None:
        # These are EVALUATION-ONLY references, never used by the optimizer.
        # Use the same preprocessing and the same train/val cuts as deployment.
        eval_common = dict(common)
        eval_common.pop('exclude_sku_ids', None)
        unseen_gallery, unseen_queries, unseen_distractors = make_unseen_sets(
            eval_common, unseen_details,
            gallery_manifest=ucfg.get('gallery_manifest', ucfg.get('manifest', dcfg['manifest'])),
            query_manifest=ucfg.get('query_manifest', ucfg.get('manifest', dcfg['manifest'])),
            sources=ucfg.get('sources', ['custom']),
            include_seen_distractors=bool(ucfg.get('include_seen_distractors', True)),
            gallery_max_per_sku=ucfg.get('gallery_max_per_sku', 5),
            seed=int(ucfg.get('seed', cfg.get('seed', 42))),
        )
        print(f'[unseen] reference gallery={len(unseen_gallery)}; '
              f'queries={len(unseen_queries)}; seen distractors='
              f'{len(unseen_distractors) if unseen_distractors is not None else 0}')

    mcfg = cfg["model"]
    if mcfg.get('head') == 'radio_raw':
        raise ValueError('RADIO raw features are for sku-radio-probe, not head training')
    model_kwargs = ({'head': str(mcfg['head'])} if 'head' in mcfg else {})
    if 'radio' in mcfg:
        model_kwargs['radio'] = dict(mcfg['radio'])
    if mcfg.get('mask_pooling'):
        model_kwargs['mask_pooling'] = True
    model = SKUEncoder(mcfg["name"], embedding_dim=int(mcfg.get("embedding_dim", 256)), pretrained=bool(mcfg.get("pretrained", True)), **model_kwargs).to(device)
    # Start a new fine-tuning run from the best public dataset model without
    # carrying over its old ArcFace class proxies or optimizer state.
    init_checkpoint = cfg.get('init_checkpoint')
    if init_checkpoint:
        checkpoint = torch.load(init_checkpoint, map_location='cpu', weights_only=True)
        if checkpoint.get('model_name') != mcfg['name']:
            raise ValueError(f"Checkpoint model {checkpoint.get('model_name')!r} != config model {mcfg['name']!r}")
        if checkpoint.get('embedding_dim') != model.embedding_dim:
            raise ValueError('Checkpoint embedding dimension mismatch')
        checkpoint_head = checkpoint.get('model_head', (checkpoint.get('config') or {}).get('model', {}).get('head', 'projection'))
        if checkpoint_head != getattr(model, 'head', 'projection'):
            raise ValueError(f'Checkpoint head {checkpoint_head!r} != requested {getattr(model, "head", "projection")!r}')
        if heldout_skus:
            # If previous task-specific training saw the identities, they are
            # NOT truly unseen, even if held out in this run.
            old_ids = checkpoint.get('class_to_idx')
            if not isinstance(old_ids, dict):
                raise ValueError('Strict unseen-SKU evaluation cannot verify the initialization '
                                 'checkpoint training identities (missing class_to_idx). '
                                 'Use pretrained backbone weights instead.')
            leaked = heldout_skus.intersection(map(str, old_ids.keys()))
            if leaked:
                raise ValueError(f'init_checkpoint previously trained on {len(leaked)} '
                                 f'unseen holdout SKU(s), e.g. {sorted(leaked)[:3]}. '
                                 'Use original ImageNet weights or a checkpoint that never saw these SKUs.')
        load_encoder_state(model, checkpoint['model'])
        print(f'[init] loaded encoder from {init_checkpoint}; new loss proxies and optimizer reset')

    lcfg = cfg.get("loss", {})
    loss_type = str(lcfg.get("type", "arcface")).lower()
    if loss_type == "arcface":
        criterion = ArcFaceLoss(
            model.embedding_dim, len(train_ds.class_to_idx),
            scale=float(lcfg.get("arcface_scale", 32.0)),
            margin=float(lcfg.get("arcface_margin", 0.30)),
        ).to(device)
    elif loss_type == "softtriple":
        criterion = SoftTripleLoss(
            model.embedding_dim, len(train_ds.class_to_idx),
            centers_per_class=int(lcfg.get("softtriple_centers_per_class", 3)),
            scale=float(lcfg.get("softtriple_scale", 20.0)),
            gamma=float(lcfg.get("softtriple_gamma", 0.1)),
            margin=float(lcfg.get("softtriple_margin", 0.01)),
            center_reg_weight=float(lcfg.get("softtriple_center_reg_weight", 0.0)),
        ).to(device)
    elif loss_type in ("cross_entropy", "ce"):
        # Plain CE classification of train identities, with the very same
        # normalized retrieval features used by the ArcFace comparison.
        criterion = None
        loss_type = "cross_entropy"
    else:
        raise ValueError(f"Unsupported loss.type={loss_type!r}; expected arcface, softtriple, cross_entropy")
    if lcfg.get('arcface_only', False):
        if loss_type != 'arcface':
            raise ValueError('loss.arcface_only requires loss.type: arcface')
        extras = {
            'supcon_weight': float(lcfg.get('supcon_weight', 0)),
            'classifier.weight': (float((lcfg.get('classifier') or {}).get('weight', 0))
                                  if (lcfg.get('classifier') or {}).get('enabled', False) else 0),
        }
        for key in ('angular_separation', 'angular_pairwise', 'annoy_positive_compactness', 'cosine_pull_push'):
            sub = lcfg.get(key) or {}
            extras[key] = float(sub.get('weight', 0)) if sub.get('enabled', False) else 0
        if any(value != 0 for value in extras.values()) or (lcfg.get('classifier') or {}).get('enabled', False):
            raise ValueError(f'ArcFace-only config cannot enable auxiliary losses/heads: {extras}')
    classifier_cfg = lcfg.get('classifier', {}) or {}
    # CE-only training always requires the classifier. ArcFace+CE is optional.
    classifier_enabled = (loss_type == 'cross_entropy') or bool(classifier_cfg.get('enabled', False))
    classifier_weight = float(classifier_cfg.get('weight', 1.0 if loss_type == 'cross_entropy' else 0.0)) if classifier_enabled else 0.0
    if classifier_weight <= 0 and classifier_enabled:
        raise ValueError('loss.classifier.weight must be > 0 when enabled')
    classifier_dropout = float(classifier_cfg.get('dropout', 0.0))
    if not 0.0 <= classifier_dropout < 1.0:
        raise ValueError('loss.classifier.dropout must be in [0,1)')
    classifier_label_smoothing = float(classifier_cfg.get('label_smoothing', 0.0))
    if not 0.0 <= classifier_label_smoothing < 1.0:
        raise ValueError('loss.classifier.label_smoothing must be in [0,1)')
    # The classifier is a training-only branch. It is saved separately in the
    # checkpoint and never changes the model.state_dict / ONNX / Annoy API.
    classifier = torch.nn.Linear(model.embedding_dim, len(train_ds.class_to_idx)).to(device) if classifier_enabled else None
    classifier_drop = torch.nn.Dropout(p=classifier_dropout)

    supcon = SupConLoss(temperature=float(lcfg.get("supcon_temperature", 0.07))).to(device)
    supcon_weight = float(lcfg.get("supcon_weight", 0.35 if loss_type == "arcface" else 0.0))
    if supcon_weight < 0:
        raise ValueError('supcon_weight must be nonnegative')
    # Optional absolute inter-SKU angular separation in image embedding space.
    # Unlike SoftTriple margin, this directly changes the geometry searched by Annoy.
    angular_cfg = (lcfg.get('angular_separation', {}) or {})
    angular_weight = float(angular_cfg.get('weight', 0.0)) if angular_cfg.get('enabled', False) else 0.0
    if angular_weight < 0:
        raise ValueError('angular_separation.weight must be nonnegative')
    angular_sep = AngularNegativeSeparationLoss(
        min_negative_angle_deg=float(angular_cfg.get('min_negative_angle_deg', 55.0)),
        hardest_k=int(angular_cfg.get('hardest_k', 5)),
    ).to(device) if angular_weight > 0 else None
    # Optional pairwise objective over actual image embeddings rather than proxies.
    # It explicitly enforces positive compactness, negative separation and a
    # per-anchor similarity gap. Keep old angular_separation configs supported.
    pair_cfg = (lcfg.get('angular_pairwise', {}) or {})
    pair_weight = float(pair_cfg.get('weight', 0.0)) if pair_cfg.get('enabled', False) else 0.0
    if pair_weight < 0:
        raise ValueError('angular_pairwise.weight must be nonnegative')
    pairwise = AngularPairwiseSeparationLoss(
        max_positive_angle_deg=float(pair_cfg.get('max_positive_angle_deg', 45.0)),
        min_negative_angle_deg=float(pair_cfg.get('min_negative_angle_deg', 55.0)),
        min_cosine_gap=float(pair_cfg.get('min_cosine_gap', 0.20)),
        hardest_positive_k=int(pair_cfg.get('hardest_positive_k', 2)),
        hardest_negative_k=int(pair_cfg.get('hardest_negative_k', 5)),
        positive_weight=float(pair_cfg.get('positive_weight', 0.25)),
        negative_weight=float(pair_cfg.get('negative_weight', 0.5)),
        gap_weight=float(pair_cfg.get('gap_weight', 0.5)),
    ).to(device) if pair_weight > 0 else None
    compact_cfg = (lcfg.get('annoy_positive_compactness', {}) or {})
    compact_weight = float(compact_cfg.get('weight', 0.0)) if compact_cfg.get('enabled', False) else 0.0
    if compact_weight < 0:
        raise ValueError('annoy_positive_compactness.weight must be nonnegative')
    compact_loss = AnnoyPositiveCompactnessLoss(
        target_distance=float(compact_cfg.get('target_distance', 0.70)),
        hardest_positive_k=int(compact_cfg.get('hardest_positive_k', 0)),
    ).to(device) if compact_weight > 0 else None
    # Preferred direct cosine objective: continuous positive attraction to 1.0,
    # and an absolute, per-negative hinge toward cosine 0.0 (configurable).
    # Legacy angular_pairwise / angular_separation settings are still supported,
    # but should be disabled if this objective is enabled to avoid double losses.
    cosine_cfg = (lcfg.get('cosine_pull_push', {}) or {})
    cosine_weight = float(cosine_cfg.get('weight', 0.0)) if cosine_cfg.get('enabled', False) else 0.0
    if cosine_weight < 0:
        raise ValueError('cosine_pull_push.weight must be nonnegative')
    cosine_loss = CosinePullPushLoss(
        negative_target_cosine=float(cosine_cfg.get('negative_target_cosine', 0.0)),
        hardest_negative_k=int(cosine_cfg.get('hardest_negative_k', 5)),
        hardest_positive_k=int(cosine_cfg.get('hardest_positive_k', 0)),
        positive_weight=float(cosine_cfg.get('positive_weight', 0.5)),
        negative_weight=float(cosine_cfg.get('negative_weight', 1.0)),
    ).to(device) if cosine_weight > 0 else None
    if cosine_loss is not None and (angular_sep is not None or pairwise is not None or compact_loss is not None):
        raise ValueError('cosine_pull_push should not be combined with angular_separation, '
                         'angular_pairwise or annoy_positive_compactness. Disable the old '
                         'losses to avoid double-counting positive/negative penalties.')
    print(f'[loss] {loss_type}, classes={len(train_ds.class_to_idx)}, CE_weight={classifier_weight}, supcon_weight={supcon_weight}, '
          f'angular_weight={angular_weight}, pair_weight={pair_weight}, '
          f'positive_compactness_weight={compact_weight}, cosine_pull_push_weight={cosine_weight}')

    tcfg = cfg["train"]
    params = list(p for p in model.parameters() if p.requires_grad) + (list(criterion.parameters()) if criterion is not None else []) + (list(classifier.parameters()) if classifier is not None else [])
    opt = torch.optim.AdamW(params, lr=float(tcfg.get("lr", 3e-4)), weight_decay=float(tcfg.get("weight_decay", 1e-4)))
    epochs = int(tcfg.get("epochs", 20))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=float(tcfg.get("min_lr", 1e-6)))
    grad_clip = float(tcfg.get("grad_clip", 1.0))
    amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    monitored_metric = ('arcface' if not validation_enabled else
                        'val_episodic_softtriple' if episodic_softtriple_validation else
                        'val_episodic_arcface' if episodic_validation else
                        'val_softtriple' if known_softtriple_validation else
                        'val_arcface' if known_arcface_validation else
                        tcfg.get('monitor') or (ecfg.get('monitor', 'target_recall_at_1')
                                                if target_gallery is not None else 'recall@1'))
    if loss_only_validation and tcfg.get('monitor', monitored_metric) != monitored_metric:
        raise ValueError(f'Loss-only validation checkpoint monitor must be {monitored_metric}')
    minimize_monitor = monitored_metric in {'arcface', 'val_arcface', 'val_episodic_arcface', 'loss', 'val_loss', 'softtriple', 'val_softtriple', 'val_episodic_softtriple', 'cross_entropy'}
    best = float('inf') if minimize_monitor else -float('inf')
    history = []
    patience = int(tcfg.get("early_stopping_patience", 0))
    stale_epochs = 0
    for epoch in range(1, epochs + 1):
        model.train()
        if criterion is not None:
            criterion.train()
        if classifier is not None:
            classifier.train()
        running = {"loss": 0.0, loss_type: 0.0, "supcon": 0.0, "angular_separation": 0.0,
                   "angular_pairwise": 0.0, "pair_positive": 0.0, "pair_negative": 0.0,
                   "pair_gap": 0.0, "annoy_positive_compactness": 0.0,
                   "cosine_pull_push": 0.0, "cosine_positive": 0.0, "cosine_negative": 0.0,
                   "classifier_ce": 0.0}
        bar = tqdm(train_loader, desc=f"epoch {epoch}/{epochs}")
        for step, (images, labels, _, _) in enumerate(bar, 1):
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with autocast_ctx(device, amp):
                # One encoder forward pass. Both heads train on the same BN-neck
                # embedding; cosine/ArcFace receives normalized features.
                if classifier is not None:
                    raw = model(images, normalize=False)
                    z = torch.nn.functional.normalize(raw, dim=-1)
                else:
                    z = model(images)
                    raw = z
                la = criterion(z, labels) if criterion is not None else z.new_zeros(())
                lce = (torch.nn.functional.cross_entropy(
                    classifier(classifier_drop(raw.float())), labels,
                    label_smoothing=classifier_label_smoothing)
                    if classifier is not None else z.new_zeros(()))
                ls = supcon(z, labels) if supcon_weight > 0 else z.new_zeros(())
                lang = angular_sep(z, labels) if angular_sep is not None else z.new_zeros(())
                pair_parts = pairwise.components(z, labels) if pairwise is not None else None
                lp = pairwise.weighted_total(pair_parts) if pair_parts is not None else z.new_zeros(())
                lc = compact_loss(z, labels) if compact_loss is not None else z.new_zeros(())
                cosine_parts = cosine_loss.components(z, labels) if cosine_loss is not None else None
                lcos = cosine_loss.weighted_total(cosine_parts) if cosine_parts is not None else z.new_zeros(())
                loss = (la + classifier_weight * lce + supcon_weight * ls + angular_weight * lang + pair_weight * lp
                        + compact_weight * lc + cosine_weight * lcos)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, grad_clip)
            scaler.step(opt); scaler.update()
            running["loss"] += float(loss.detach())
            running[loss_type] += float((la if criterion is not None else classifier_weight * lce).detach())
            running["classifier_ce"] += float(lce.detach())
            running["supcon"] += float(ls.detach())
            running["angular_separation"] += float(lang.detach())
            running["angular_pairwise"] += float(lp.detach())
            running["annoy_positive_compactness"] += float(lc.detach())
            running["cosine_pull_push"] += float(lcos.detach())
            if cosine_parts is not None:
                running["cosine_positive"] += float(cosine_parts['positive'].detach())
                running["cosine_negative"] += float(cosine_parts['negative'].detach())
            if pair_parts is not None:
                for name in ("positive", "negative", "gap"):
                    running[f"pair_{name}"] += float(pair_parts[name].detach())
            bar.set_postfix(loss=running["loss"] / step, primary=running[loss_type] / step,
                            pair=running["angular_pairwise"] / step, cosine=running["cosine_pull_push"] / step)
        sched.step()

        if episodic_softtriple_validation:
            metrics = {'val_episodic_softtriple': evaluate_episodic_softtriple_loss(
                model, episodic_support, episodic_queries, device, episodic_skus,
                centers_per_class=int(lcfg.get('softtriple_centers_per_class', 3)),
                margin=float(lcfg.get('softtriple_margin', 0.01)),
                gamma=float(lcfg.get('softtriple_gamma', 0.1)),
                scale=float(lcfg.get('softtriple_scale', 20.0)))}
        elif episodic_validation:
            metrics = {'val_episodic_arcface': evaluate_episodic_arcface_loss(
                model, episodic_support, episodic_queries, device, episodic_skus,
                margin=float(lcfg.get('arcface_margin', 0.30)),
                scale=float(lcfg.get('arcface_scale', 32.0)))}
        elif known_arcface_validation:
            metrics = {'val_arcface': evaluate_arcface_loss(
                model, criterion, val_loader, device, train_ds.class_to_idx, amp=amp)}
        elif known_softtriple_validation:
            metrics = {'val_softtriple': evaluate_softtriple_loss(
                model, criterion, val_loader, device, train_ds.class_to_idx, amp=amp)}
        elif validation_enabled:
            emb, ids = collect_embeddings(model, val_loader, device)
            metrics = retrieval_metrics(emb, ids, ks=(1, 3, 5))
        else:
            metrics = {}
        if target_gallery is not None:
            # Import locally to avoid a dependency cycle (the CLI reuses
            # resolve_device from this module).
            from .pipeline_eval import encode_dataset, retrieval_report
            gvec = encode_dataset(model, target_gallery, device,
                                  int(dcfg.get('eval_batch_size', 128)), workers)
            qvec = encode_dataset(model, target_queries, device,
                                  int(dcfg.get('eval_batch_size', 128)), workers)
            target_stats, _ = retrieval_report(
                gvec, target_gallery.df.sku_id.astype(str).tolist(), qvec,
                target_queries.df.sku_id.astype(str).tolist(),
                threshold=ecfg.get('threshold'), top_k=int(ecfg.get('top_k', 5)),
                backend=ecfg.get('backend', 'exact'),
                positive_annoy_distance_limit=float(ecfg.get('positive_annoy_distance_limit', 0.8)),
                max_annoy_distance=ecfg.get('max_annoy_distance'),
            )
            metrics.update(target_metrics_from_report(target_stats))
        if unseen_gallery is not None:
            unseen_stats, _ = evaluate_unseen(
                model, device, unseen_gallery, unseen_queries, unseen_distractors,
                batch_size=int(dcfg.get('eval_batch_size', 128)), workers=workers,
                top_k=int(ucfg.get('top_k', 5)), backend=ucfg.get('backend', 'exact'),
                threshold=ucfg.get('threshold'),
                positive_annoy_distance_limit=float(ucfg.get('positive_annoy_distance_limit', 0.8)),
                max_annoy_distance=ucfg.get('max_annoy_distance'),
            )
            metrics.update(unseen_stats)
        if ycfg.get('enabled', False) and epoch % int(ycfg.get('every_epochs', 1)) == 0:
            from .yolo_gt_eval import evaluate as evaluate_yolo_gt
            gt_metrics = evaluate_yolo_gt(
                checkpoint=None,
                model_override=model,
                device_override=device,
                data_config=dcfg,
                dataset=Path(ycfg['dataset']),
                split=ycfg.get('split', 'val'),
                data_yaml=Path(ycfg['data_yaml']) if ycfg.get('data_yaml') else None,
                gallery_manifest=Path(ycfg['gallery_manifest']) if ycfg.get('gallery_manifest') else None,
                cutouts=Path(ycfg['cutouts']) if ycfg.get('cutouts') else None,
                gallery_split=ycfg.get('gallery_split', 'train'),
                backend=ycfg.get('backend', 'exact'),
                max_annoy_distance=float(ycfg.get('max_annoy_distance', 0.8)),
                batch_size=int(ycfg.get('batch_size', dcfg.get('eval_batch_size', 128))),
                workers=int(ycfg.get('workers', workers)),
                device_name=str(device),
                top_k=int(ycfg.get('top_k', 5)),
                trees=int(ycfg.get('trees', 50)),
                search_k=int(ycfg.get('search_k', -1)),
                output_dir=out / 'yolo_gt' / f'epoch_{epoch:03d}',
                target_sku=ycfg.get('target_sku'),
                allow_missing_gallery=bool(ycfg.get('allow_missing_gallery', False)),
                save_failures=int(ycfg.get('save_failures', 32)),
            )
            metrics.update({
                'yolo_gt_recall_at_1': gt_metrics['known_recall_at_1_with_rejection'],
                'yolo_gt_recall_at_5': gt_metrics['known_recall_at_k_without_rejection'],
                'yolo_gt_known_accept_rate': gt_metrics['known_query_accept_rate'],
                'yolo_gt_scene_target_recall': gt_metrics['scene_target_recall'],
                'yolo_gt_localized_recall': gt_metrics['scene_target_localized_recall'],
                'yolo_gt_scene_target_precision': gt_metrics['scene_target_precision'],
                'yolo_gt_false_accept_rate': gt_metrics['scene_target_absent_false_accept_rate'],
                'yolo_gt_positive_distance_p95': gt_metrics['known_positive_annoy_distance_p95'],
            })
        metrics.update({k: v / max(1, len(train_loader)) for k, v in running.items()})
        metrics["epoch"] = epoch
        metrics["lr"] = opt.param_groups[0]["lr"]
        history.append(metrics)
        print(metrics)

        state = {
            "model": encoder_state_for_checkpoint(model),
            "loss_type": loss_type,
            "loss_state": criterion.state_dict() if criterion is not None else {},
            **({"arcface": criterion.state_dict()} if loss_type == "arcface" else
               {"softtriple": criterion.state_dict()} if loss_type == "softtriple" else {}),
            "classifier_state": classifier.state_dict() if classifier is not None else None,
            "classifier_weight": classifier_weight,
            "model_head": getattr(model, "head", "projection"),
            "model_name": mcfg["name"],
            "embedding_dim": model.embedding_dim,
            "class_to_idx": train_ds.class_to_idx,
            "unseen_holdout_skus": sorted(heldout_skus),
            "config": cfg,
            "epoch": epoch,
            "metrics": metrics,
        }
        torch.save(state, out / "last.pt")
        if monitored_metric not in metrics:
            raise ValueError(f'Unknown checkpoint monitor={monitored_metric!r}')
        score = metrics[monitored_metric]
        improved = score is not None and (score < best if minimize_monitor else score > best)
        if improved:
            best = score
            stale_epochs = 0
            torch.save(state, out / "best.pt")
        else:
            stale_epochs += 1
        save_json(history, out / "history.json")
        if patience > 0 and stale_epochs >= patience:
            print(f'[early-stop] {monitored_metric} did not improve for {patience} epochs')
            break

    print(f"Best {monitored_metric}={best:.4f}; checkpoint: {out / 'best.pt'}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument('--cutouts', type=Path, default=None,
                    help='Use cutouts/<sku_id>/**/*.png directly; overrides data.manifest/data.root')
    args = ap.parse_args()
    train_one(args.config, cutouts=args.cutouts)

if __name__ == "__main__":
    main()
