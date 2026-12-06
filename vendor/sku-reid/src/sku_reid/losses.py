from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F


class ArcFaceLoss(nn.Module):
    """ArcFace classification objective over normalized embeddings."""

    def __init__(self, embedding_dim: int, num_classes: int, scale: float = 32.0, margin: float = 0.30):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_classes, embedding_dim))
        nn.init.xavier_uniform_(self.weight)
        self.scale = scale
        self.margin = margin
        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)
        self.th = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

    def logits(self, embeddings: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        cosine = F.linear(F.normalize(embeddings), F.normalize(self.weight)).clamp(-1 + 1e-7, 1 - 1e-7)
        if labels is None:
            return cosine * self.scale
        sine = torch.sqrt((1.0 - cosine.square()).clamp_min(0.0))
        phi = cosine * self.cos_m - sine * self.sin_m
        phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = F.one_hot(labels, num_classes=self.weight.shape[0]).to(dtype=cosine.dtype)
        return (one_hot * phi + (1.0 - one_hot) * cosine) * self.scale

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return F.cross_entropy(self.logits(embeddings, labels), labels)


class SupConLoss(nn.Module):
    """Supervised contrastive loss for L2-normalized embeddings."""

    def __init__(self, temperature: float = 0.07):
        super().__init__()
        self.temperature = temperature

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        z = F.normalize(embeddings, dim=-1)
        logits = z @ z.T / self.temperature
        logits = logits - logits.max(dim=1, keepdim=True).values.detach()

        same = labels[:, None].eq(labels[None, :])
        eye = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
        positives = same & ~eye
        valid = positives.any(dim=1)
        if not valid.any():
            return embeddings.new_zeros(())

        exp_logits = torch.exp(logits) * (~eye)
        log_prob = logits - torch.log(exp_logits.sum(dim=1, keepdim=True).clamp_min(1e-12))
        mean_pos = (log_prob * positives).sum(dim=1) / positives.sum(dim=1).clamp_min(1)
        return -mean_pos[valid].mean()


class SoftTripleLoss(nn.Module):
    """SoftTriple metric classification with K learnable proxies per SKU.

    Reference: Qian et al., "SoftTriple Loss: Deep Metric Learning Without
    Triplet Sampling", ICCV 2019.

    No viewpoint labels are required: within-class centers are assigned softly
    using the cosine similarity between the embedding and every class proxy.
    Parameters are kept in float32 for stable AMP training.
    """

    def __init__(
        self,
        embedding_dim: int,
        num_classes: int,
        centers_per_class: int = 3,
        scale: float = 20.0,
        gamma: float = 0.1,
        margin: float = 0.01,
        center_reg_weight: float = 0.0,
    ):
        super().__init__()
        if embedding_dim <= 0 or num_classes <= 1 or centers_per_class <= 0:
            raise ValueError('SoftTriple expects embedding_dim>0, num_classes>1 and centers_per_class>0')
        if scale <= 0 or gamma <= 0 or not 0 <= margin < 1 or center_reg_weight < 0:
            raise ValueError('SoftTriple requires positive scale/gamma, margin in [0,1), nonnegative regularization')
        self.centers = nn.Parameter(torch.empty(num_classes, centers_per_class, embedding_dim, dtype=torch.float32))
        nn.init.normal_(self.centers, std=0.01)
        self.num_classes = num_classes
        self.centers_per_class = centers_per_class
        self.scale = float(scale)
        self.gamma = float(gamma)
        self.margin = float(margin)
        self.center_reg_weight = float(center_reg_weight)

    def class_similarities(self, embeddings: torch.Tensor) -> torch.Tensor:
        """Return per-SKU soft-assigned similarity, shape (batch, classes)."""
        # Compute the loss in FP32 even inside autocast; class-center assignment
        # becomes fragile with FP16 for tens of thousands of prototypes.
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            z = F.normalize(embeddings.float(), dim=-1)
            centers = F.normalize(self.centers.float(), dim=-1)
            cosines = z @ centers.flatten(0, 1).T
            cosines = cosines.view(z.shape[0], self.num_classes, self.centers_per_class)
            assignments = F.softmax(cosines / self.gamma, dim=-1)
            return (cosines * assignments).sum(-1)

    def logits(self, embeddings: torch.Tensor, labels: torch.Tensor | None = None) -> torch.Tensor:
        similarities = self.class_similarities(embeddings)
        if labels is not None:
            if labels.ndim != 1 or labels.shape[0] != similarities.shape[0]:
                raise ValueError('SoftTriple label shape mismatch')
            similarities = similarities - self.margin * F.one_hot(labels.long(), self.num_classes).to(similarities.dtype)
        return similarities * self.scale

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        loss = F.cross_entropy(self.logits(embeddings, labels), labels)
        if self.center_reg_weight and self.centers_per_class > 1:
            centers = F.normalize(self.centers.float(), dim=-1)
            pair_cosine = centers @ centers.transpose(-1, -2)
            mask = torch.triu(torch.ones(self.centers_per_class, self.centers_per_class,
                                         device=centers.device, dtype=torch.bool), diagonal=1)
            # Standard SoftTriple center regularization reduces the number of
            # redundant centers; keep it disabled by default for diverse views.
            intra_dist = torch.sqrt((2 - 2 * pair_cosine[:, mask]).clamp_min(1e-9))
            loss = loss + self.center_reg_weight * intra_dist.mean()
        return loss


class AngularNegativeSeparationLoss(nn.Module):
    """Penalize *image-to-image* different-SKU similarities above an angular cap.

    Unlike SoftTriple's learned class proxies, this operates on precisely the
    normalized embeddings used for gallery/query cosine retrieval. Every label
    different from the anchor is a negative; only the hardest top_k negatives
    in the current P x K batch contribute. No mining index is needed.

    The cap is an absolute minimum inter-class angle (in degrees), not an
    additive SoftTriple margin. It does not force dissimilar viewpoints of the
    same SKU to merge. Duplicate identities with different labels are dangerous.
    """

    def __init__(self, min_negative_angle_deg: float = 55.0, hardest_k: int = 5):
        super().__init__()
        if not (0.0 < min_negative_angle_deg < 180.0):
            raise ValueError('min_negative_angle_deg must be in (0, 180)')
        if hardest_k < 1:
            raise ValueError('hardest_k must be >= 1')
        self.min_negative_angle_deg = float(min_negative_angle_deg)
        self.hardest_k = int(hardest_k)
        self.max_negative_cosine = math.cos(math.radians(self.min_negative_angle_deg))

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim != 2 or labels.ndim != 1 or len(embeddings) != len(labels):
            raise ValueError('expected embeddings [batch, dim] and labels [batch]')
        # FP32 helps preserve gradient resolution when cosine approaches one.
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            z = F.normalize(embeddings.float(), dim=-1)
            cosine = z @ z.T
            negative = labels[:, None].ne(labels[None, :])
            count = negative.sum(dim=1)
            valid = count > 0
            if not valid.any():
                return embeddings.sum() * 0.0
            hardest = cosine.masked_fill(~negative, -float('inf'))
            values = hardest.topk(k=min(self.hardest_k, len(labels)-1), dim=1).values
            finite = torch.isfinite(values)
            violations = F.relu(values[finite] - self.max_negative_cosine)
            return violations.square().mean()


class AngularPairwiseSeparationLoss(nn.Module):
    """Pull same-SKU image embeddings together and push different-SKU ones apart.

    All embeddings are L2-normalized, matching cosine/Annoy-angular retrieval.
    No view labels, proxies, FAISS, or extra image annotations are needed.

    Three squared hinge penalties are combined:
      * hardest positives must have cosine >= cos(max_positive_angle_deg)
      * hardest negatives must have cosine <= cos(min_negative_angle_deg)
      * hardest-positive cosine should exceed hardest-negative cosine by
        at least ``min_cosine_gap`` for each anchor.

    Keeping the positive angle relatively permissive is important for
    different sides of the same physical package.  Only active violations
    receive gradients, unlike objectives that force all views to coincide.
    """

    def __init__(
        self,
        max_positive_angle_deg: float = 45.0,
        min_negative_angle_deg: float = 55.0,
        min_cosine_gap: float = 0.20,
        hardest_positive_k: int = 2,
        hardest_negative_k: int = 5,
        positive_weight: float = 0.25,
        negative_weight: float = 0.50,
        gap_weight: float = 0.50,
    ):
        super().__init__()
        if not (0.0 < max_positive_angle_deg < 180.0):
            raise ValueError('max_positive_angle_deg must be in (0, 180)')
        if not (0.0 < min_negative_angle_deg < 180.0):
            raise ValueError('min_negative_angle_deg must be in (0, 180)')
        if not (0.0 <= min_cosine_gap <= 2.0):
            raise ValueError('min_cosine_gap must be in [0, 2]')
        if hardest_positive_k < 1 or hardest_negative_k < 1:
            raise ValueError('hardest_positive_k and hardest_negative_k must be >= 1')
        if min(positive_weight, negative_weight, gap_weight) < 0:
            raise ValueError('angular pairwise weights must be nonnegative')
        self.min_positive_cosine = math.cos(math.radians(max_positive_angle_deg))
        self.max_negative_cosine = math.cos(math.radians(min_negative_angle_deg))
        self.min_cosine_gap = float(min_cosine_gap)
        self.hardest_positive_k = int(hardest_positive_k)
        self.hardest_negative_k = int(hardest_negative_k)
        self.positive_weight = float(positive_weight)
        self.negative_weight = float(negative_weight)
        self.gap_weight = float(gap_weight)

    def components(self, embeddings: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
        if embeddings.ndim != 2 or labels.ndim != 1 or len(embeddings) != len(labels):
            raise ValueError('expected embeddings [batch, dim] and labels [batch]')
        if embeddings.shape[0] < 2:
            zero = embeddings.sum() * 0.0
            return dict(positive=zero, negative=zero, gap=zero)
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            z = F.normalize(embeddings.float(), dim=-1)
            cosine = z @ z.T
            eye = torch.eye(len(labels), device=labels.device, dtype=torch.bool)
            positive = labels[:, None].eq(labels[None, :]) & ~eye
            negative = labels[:, None].ne(labels[None, :])

            def hardest(mask: torch.Tensor, k: int, largest: bool) -> tuple[torch.Tensor, torch.Tensor]:
                fill = -float('inf') if largest else float('inf')
                ordered = cosine.masked_fill(~mask, fill)
                values = ordered.topk(k=min(k, len(labels) - 1), dim=1, largest=largest).values
                valid = torch.isfinite(values)
                # Return a per-anchor average, with zero for anchors lacking pairs.
                mean = values.masked_fill(~valid, 0.0).sum(dim=1) / valid.sum(dim=1).clamp_min(1)
                return mean, valid.any(dim=1)

            pos_sim, has_pos = hardest(positive, self.hardest_positive_k, largest=False)
            neg_sim, has_neg = hardest(negative, self.hardest_negative_k, largest=True)
            zero = cosine.sum() * 0.0
            pos_loss = F.relu(self.min_positive_cosine - pos_sim[has_pos]).square().mean() if has_pos.any() else zero
            neg_loss = F.relu(neg_sim[has_neg] - self.max_negative_cosine).square().mean() if has_neg.any() else zero
            has_both = has_pos & has_neg
            gap_loss = (
                F.relu(self.min_cosine_gap + neg_sim[has_both] - pos_sim[has_both]).square().mean()
                if has_both.any() else zero
            )
            return dict(positive=pos_loss, negative=neg_loss, gap=gap_loss)

    def weighted_total(self, components: dict[str, torch.Tensor]) -> torch.Tensor:
        return (
            self.positive_weight * components['positive']
            + self.negative_weight * components['negative']
            + self.gap_weight * components['gap']
        )

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.weighted_total(self.components(embeddings, labels))


class AnnoyPositiveCompactnessLoss(nn.Module):
    """Pull same-SKU image vectors inside a target Annoy *angular distance*.

    Annoy angular distance is sqrt(2 - 2*cosine) on unit embeddings.  We
    compare squared distances to avoid unstable sqrt gradients near identical
    vectors. Labels alone define positives; no view annotations are needed.

    ``hardest_positive_k=0`` includes ALL positive pairs in the current batch.
    The loss cannot promise global compactness across unobserved views/captures.
    """

    def __init__(self, target_distance: float = 0.70, hardest_positive_k: int = 0):
        super().__init__()
        if not (0.0 < target_distance < 2.0):
            raise ValueError('target_distance must be in (0, 2) for Annoy angular distance')
        if hardest_positive_k < 0:
            raise ValueError('hardest_positive_k must be 0 (all) or positive')
        self.target_distance = float(target_distance)
        self.hardest_positive_k = int(hardest_positive_k)

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        if embeddings.ndim != 2 or labels.ndim != 1 or len(embeddings) != len(labels):
            raise ValueError('expected embeddings [batch, dim] and labels [batch]')
        if len(labels) < 2:
            return embeddings.sum() * 0.0
        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            z = F.normalize(embeddings.float(), dim=-1)
            cos = (z @ z.T).clamp(-1, 1)
            same = labels[:, None].eq(labels[None, :])
            same.fill_diagonal_(False)
            if not same.any():
                return embeddings.sum() * 0.0
            d_squared = (2.0 - 2.0 * cos).clamp_min(0.0)
            violation = F.relu(d_squared - self.target_distance ** 2).square()
            if self.hardest_positive_k == 0:
                return violation[same].mean()
            # Select largest positive distances (hardest same-SKU pairs) per
            # anchor. Absent pairs are ignored, not added as zeros.
            ordered = d_squared.masked_fill(~same, -float('inf'))
            k = min(self.hardest_positive_k, len(labels) - 1)
            selected = ordered.topk(k, dim=1).values
            selected = selected[torch.isfinite(selected)]
            return F.relu(selected - self.target_distance ** 2).square().mean()


class CosinePullPushLoss(nn.Module):
    """Continuous within-SKU attraction and hard inter-SKU cosine repulsion.

    Positive pairs minimize (1 - cosine), so there is *no* arbitrary positive
    similarity threshold at which the attraction is turned off. The k most
    similar different-SKU samples per anchor receive a squared hinge penalty
    above ``negative_target_cosine`` (default 0 = orthogonality).

    The loss compares actual image embeddings, not SoftTriple proxies. P x K
    class-balanced batches are assumed for a useful selection of hard pairs;
    class labels alone supply positive/negative pair information.

    A zero cosine target is soft, not a guarantee that all identities will be
    orthogonal (especially when the number of identities exceeds dimension).
    """

    def __init__(
        self,
        negative_target_cosine: float = 0.0,
        hardest_negative_k: int = 5,
        hardest_positive_k: int = 0,
        positive_weight: float = 0.5,
        negative_weight: float = 1.0,
    ):
        super().__init__()
        if not (-1.0 <= negative_target_cosine < 1.0):
            raise ValueError('negative_target_cosine must be in [-1, 1)')
        if hardest_negative_k < 0 or hardest_positive_k < 0:
            raise ValueError('hardest_positive_k and hardest_negative_k must be >= 0 (0 = all)')
        if min(positive_weight, negative_weight) < 0:
            raise ValueError('positive_weight and negative_weight must be nonnegative')
        self.negative_target_cosine = float(negative_target_cosine)
        self.hardest_negative_k = int(hardest_negative_k)
        self.hardest_positive_k = int(hardest_positive_k)
        self.positive_weight = float(positive_weight)
        self.negative_weight = float(negative_weight)

    def components(self, embeddings: torch.Tensor, labels: torch.Tensor) -> dict[str, torch.Tensor]:
        if embeddings.ndim != 2 or labels.ndim != 1 or embeddings.shape[0] != labels.shape[0]:
            raise ValueError('expected embeddings [batch, dim] and labels [batch]')
        if embeddings.shape[0] < 2:
            zero = embeddings.sum() * 0.0
            return {'positive': zero, 'negative': zero}

        with torch.autocast(device_type=embeddings.device.type, enabled=False):
            z = F.normalize(embeddings.float(), dim=-1)
            cosine = (z @ z.T).clamp(-1.0, 1.0)
            same = labels[:, None].eq(labels[None, :])
            eye = torch.eye(labels.shape[0], dtype=torch.bool, device=labels.device)
            positives = same & ~eye
            negatives = ~same
            zero = cosine.sum() * 0.0

            if self.positive_weight > 0 and positives.any():
                if self.hardest_positive_k == 0:
                    positive_sims = cosine[positives]
                else:
                    # Least similar positives are the ones that need attraction.
                    ranked = cosine.masked_fill(~positives, float('inf'))
                    chosen = ranked.topk(
                        min(self.hardest_positive_k, len(labels) - 1),
                        dim=1, largest=False,
                    ).values
                    positive_sims = chosen[torch.isfinite(chosen)]
                positive_loss = (1.0 - positive_sims).mean()
            else:
                positive_loss = zero

            if self.negative_weight > 0 and negatives.any():
                if self.hardest_negative_k == 0:
                    negative_sims = cosine[negatives]
                else:
                    ranked = cosine.masked_fill(~negatives, -float('inf'))
                    chosen = ranked.topk(
                        min(self.hardest_negative_k, len(labels) - 1), dim=1,
                    ).values
                    negative_sims = chosen[torch.isfinite(chosen)]
                # Penalize *each selected pair* individually. Unlike averaging
                # cosine before applying a hinge, one very hard negative cannot
                # be concealed by easier negatives.
                negative_loss = F.relu(negative_sims - self.negative_target_cosine).square().mean()
            else:
                negative_loss = zero

            return {'positive': positive_loss, 'negative': negative_loss}

    def weighted_total(self, components: dict[str, torch.Tensor]) -> torch.Tensor:
        return (self.positive_weight * components['positive']
                + self.negative_weight * components['negative'])

    def forward(self, embeddings: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        return self.weighted_total(self.components(embeddings, labels))
