"""Training-free retrieval boosts.

These utilities post-process image features and/or re-order results at
inference time. They do not touch the dataset or the model weights; they only
change the ranking function used for retrieval, which is what drives the
Recall@k numbers.

All routines operate on torch tensors of shape [N, D] (gallery) and
[M, D] (queries).
"""

import numpy as np
import torch
import torch.nn.functional as F


def l2_normalize(x):
    return F.normalize(x, dim=-1)


def center_whiten(gallery, query, drop_top=0, eps=1e-5, reg=0.0):
    """PCA-whiten features using gallery statistics only.

    Removes the dominant mean direction and equalizes per-dimension variance,
    which reduces the anisotropy/hubness of CLIP embeddings. ``drop_top`` > 0
    additionally discards the top principal directions (all-but-the-top).

    Returns L2-normalized (gallery, query).
    """
    if gallery.numel() == 0 or query.numel() == 0:
        return l2_normalize(gallery), l2_normalize(query)

    gallery = gallery.float()
    query = query.float()

    mu = gallery.mean(dim=0, keepdim=True)
    g = gallery - mu
    q = query - mu

    n = max(g.shape[0] - 1, 1)
    cov = (g.t() @ g) / n

    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.clamp_min(eps)
    if reg and reg > 0:
        # Floor tiny eigenvalues so that near-null directions are not blown up
        # by 1/sqrt(lambda). Without this, whitening a small gallery is very
        # unstable and can destroy recall.
        floor = reg * evals.mean()
        evals = evals.clamp_min(max(eps, float(floor)))
    inv_sqrt = evals.rsqrt()

    if drop_top > 0:
        drop_top = min(drop_top, inv_sqrt.numel() - 1)
        if drop_top > 0:
            inv_sqrt[-drop_top:] = 0.0

    # W = U diag(1/sqrt(lambda)) U^T
    w = (evecs * inv_sqrt.unsqueeze(0)) @ evecs.t()
    g = g @ w
    q = q @ w

    return l2_normalize(g), l2_normalize(q)


def database_augmentation(feats, k=3, alpha=0.3):
    """Database-side Augmentation (DBA).

    Each gallery feature is smoothed with the mean of its own top-k neighbours.
    Reduces intra-cluster variance / hubness.
    """
    if feats.shape[0] <= 1 or alpha <= 0 or k <= 0:
        return l2_normalize(feats)

    x = l2_normalize(feats.float())
    sim = x @ x.t()
    sim.fill_diagonal_(-1.0)
    k = min(k, x.shape[0] - 1)
    _, idx = sim.topk(k, dim=-1)
    neigh = x[idx].mean(dim=1)
    return l2_normalize((1.0 - alpha) * x + alpha * neigh)


def query_expansion(query, gallery, k=3, alpha=0.3):
    """Alpha Query Expansion (Rocchio-style pseudo relevance feedback)."""
    if gallery.shape[0] == 0 or alpha <= 0 or k <= 0:
        return l2_normalize(query)

    q = l2_normalize(query.float())
    g = l2_normalize(gallery.float())
    sim = q @ g.t()
    k = min(k, g.shape[0])
    _, idx = sim.topk(k, dim=-1)
    neigh = g[idx].mean(dim=1)
    return l2_normalize((1.0 - alpha) * q + alpha * neigh)


def apply_feature_boosts(gallery, query, whiten=False, whiten_drop=0,
                         whiten_reg=0.0, dba_k=0, dba_alpha=0.3,
                         aqe_k=0, aqe_alpha=0.3):
    """Apply the feature-space boosts in a sensible order.

    Order: whiten (or plain normalize) -> DBA on gallery -> alphaQE on query.
    Returns L2-normalized (gallery, query).
    """
    if whiten:
        gallery, query = center_whiten(
            gallery, query, drop_top=whiten_drop, reg=whiten_reg)
    else:
        gallery, query = l2_normalize(gallery), l2_normalize(query)

    if dba_k and dba_k > 0:
        gallery = database_augmentation(gallery, k=dba_k, alpha=dba_alpha)
    if aqe_k and aqe_k > 0:
        query = query_expansion(query, gallery, k=aqe_k, alpha=aqe_alpha)

    return gallery, query


def k_reciprocal_rerank(query, gallery, k1=20, lambda_value=0.3):
    """Simplified k-reciprocal re-ranking (Zhong et al. 2017).

    Builds the k-reciprocal neighbour sets over query+gallery, computes the
    Jaccard distance between those sets and blends it with the original
    distance. Returns a [M, N] distance matrix (queries x gallery).
    """
    q = l2_normalize(query.float())
    g = l2_normalize(gallery.float())
    all_f = torch.cat([q, g], dim=0)
    n = all_f.shape[0]

    orig = (1.0 - all_f @ all_f.t()).clamp_min(0.0)
    dist_np = orig.detach().cpu().numpy()

    init = np.argsort(dist_np, axis=1)
    k1 = max(1, min(k1, n - 1))

    v = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        forward = set(init[i, :k1].tolist())
        reciprocal = [c for c in forward if i in set(init[c, :k1].tolist())]
        if reciprocal:
            v[i, reciprocal] = 1.0

    vv = v @ v.T
    sums = v.sum(axis=1, keepdims=True)
    jaccard = 1.0 - vv / (sums + sums.T - vv + 1e-8)

    final = (1.0 - lambda_value) * jaccard + lambda_value * dist_np
    final = final[: q.shape[0], q.shape[0]:]
    return torch.from_numpy(final).to(query.device)


def csls_similarity(query, gallery, k=20):
    """Cross-domain Similarity Local Scaling (CSLS).

    Returns a similarity matrix (higher = better) where each score is rescaled
    by the mean top-k similarity of the query and of the gallery item. This
    reduces hubness (a few gallery items dominating every query) without
    touching the feature space.
    """
    q = l2_normalize(query.float())
    g = l2_normalize(gallery.float())
    sim = q @ g.t()
    k = max(1, min(k, sim.shape[1], sim.shape[0]))
    rq = sim.topk(k, dim=1).values.mean(dim=1, keepdim=True)
    rg = sim.topk(k, dim=0).values.mean(dim=0, keepdim=True)
    return 2.0 * sim - rq - rg


def encode_images_with_tta(model, images, flip=True):
    """Encode images, optionally averaging the original and a horizontal flip.

    This is an inference-time transform only; the dataset is untouched.
    """
    feats = model.encode_image(images)
    if flip:
        feats = feats + model.encode_image(torch.flip(images, dims=[-1]))
    return feats
