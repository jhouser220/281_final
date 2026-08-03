"""Feature engineering.

Two representations, both routed through preprocessing (Macenko stain
normalization; padding handled):

- Patch features: each tile -> a 14x14 grid of 16x16 patches, 33 features/patch,
  each labelled by the majority semantic class inside it. This is the main
  model-ready table.
- Whole-tile features: the team's Canny-edge and HOG descriptors, kept for
  comparison and now computed on stain-normalized tiles with the padding-border
  edge artifact removed.
"""
from collections import Counter

import numpy as np
from skimage.color import rgb2hed
from skimage.feature import canny, hog, local_binary_pattern
from skimage.filters import threshold_otsu
from skimage.measure import label as cc_label
from skimage.util import img_as_ubyte
from tqdm import tqdm

from .preprocessing import (PATCH, content_bbox, macenko_normalize,
                            valid_patch_mask)

N_ORIENT = 9
LBP_P, LBP_R = 8, 1
N_LBP_BINS = LBP_P + 2

# color(12) + lbp(10) + hog(9) + nuclei(2) = 33 features per patch
FEATURE_NAMES = (
    ["R_mean", "G_mean", "B_mean", "R_std", "G_std", "B_std",
     "H_mean", "E_mean", "D_mean", "H_std", "E_std", "D_std"]
    + [f"lbp_{i}" for i in range(N_LBP_BINS)]
    + [f"hog_{i}" for i in range(N_ORIENT)]
    + ["nuc_frac", "nuc_count"]
)

# With spatial context we append the mean of each patch's 8 neighbours' features,
# so a patch is described by its own 33 features + its neighbourhood's 33 = 66.
FEATURE_NAMES_CONTEXT = FEATURE_NAMES + [f"{n}_nbr" for n in FEATURE_NAMES]


def _neighbor_mean(grid, valid=None):
    """Mean of the valid 8-neighbours for each cell of a ``(nR, nC, F)`` grid.

    ``valid`` prevents artificial padding patches from contributing context to
    real tissue patches. When it is omitted, every grid cell is used.
    """
    nR, nC, _ = grid.shape
    s = np.zeros_like(grid)
    c = np.zeros((nR, nC, 1), dtype=np.float32)
    if valid is None:
        valid = np.ones((nR, nC), dtype=bool)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            sr, dr_dst = slice(max(0, dr), nR + min(0, dr)), slice(max(0, -dr), nR + min(0, -dr))
            sc, dc_dst = slice(max(0, dc), nC + min(0, dc)), slice(max(0, -dc), nC + min(0, -dc))
            source_valid = valid[sr, sc][..., None]
            s[dr_dst, dc_dst] += grid[sr, sc] * source_valid
            c[dr_dst, dc_dst] += source_valid
    return s / np.clip(c, 1, None)


def patch_features_for_tile(image_chw, semantic_mask, patch=PATCH, stain_normalize=True):
    """(feats, labels) for every patch. 33 features: color/stain, LBP, HOG, nuclei."""
    img = np.transpose(image_chw, (1, 2, 0)).astype(np.float32)
    if img.max() > 1.0:
        img = img / img.max()
    if stain_normalize:
        img = macenko_normalize(img)
    H, W, _ = img.shape

    gray = img.mean(axis=2)
    hed = rgb2hed(img)                       # hematoxylin / eosin / DAB
    lbp = local_binary_pattern(img_as_ubyte(gray), LBP_P, LBP_R, method="uniform")

    # nucleus map: threshold the image's hematoxylin channel (no instance_mask -> no leak)
    h_chan = hed[:, :, 0]
    try:
        thr = threshold_otsu(h_chan)
    except ValueError:
        thr = float(h_chan.mean())
    nuclei = h_chan > thr

    feats, labels = [], []
    for r in range(0, H - patch + 1, patch):
        for c in range(0, W - patch + 1, patch):
            sl = (slice(r, r + patch), slice(c, c + patch))
            rgb_p, hed_p, gray_p, lbp_p = img[sl], hed[sl], gray[sl], lbp[sl]
            nuc_p, mask_p = nuclei[sl], semantic_mask[sl]

            color = np.concatenate([
                rgb_p.reshape(-1, 3).mean(0), rgb_p.reshape(-1, 3).std(0),
                hed_p.reshape(-1, 3).mean(0), hed_p.reshape(-1, 3).std(0),
            ])
            lbp_hist, _ = np.histogram(lbp_p, bins=N_LBP_BINS,
                                       range=(0, N_LBP_BINS), density=True)
            hog_vec = hog(gray_p, orientations=N_ORIENT,
                          pixels_per_cell=(patch, patch),
                          cells_per_block=(1, 1), feature_vector=True)
            nuc_frac = float(nuc_p.mean())
            nuc_count = float(cc_label(nuc_p).max())

            feats.append(np.concatenate([color, lbp_hist, hog_vec,
                                         [nuc_frac, nuc_count]]).astype(np.float32))
            labels.append(Counter(mask_p.ravel()).most_common(1)[0][0])

    return np.asarray(feats, np.float32), np.asarray(labels, np.int64)


def build_split(dataset, patch=PATCH, drop_padding=True, min_content=0.5,
                stain_normalize=True, context=False, return_metadata=False):
    """Stack patch features/labels over a split.

    ``context=True`` appends valid-neighbour means (33 -> 66). When
    ``return_metadata=True``, row-aligned tile/sample identifiers are returned
    so deep embeddings, grouped uncertainty estimates, and audit plots can use
    exactly the same observations.
    """
    side = (224 - patch) // patch + 1
    Xs, ys = [], []
    tile_indices, patch_indices, sample_names, tile_names = [], [], [], []
    for tile_idx, item in enumerate(tqdm(dataset, desc="patches")):
        f, l = patch_features_for_tile(item["image"], item["semantic_mask"],
                                       patch, stain_normalize=stain_normalize)
        keep = valid_patch_mask(item["image"], patch, min_content=min_content)
        if context:
            grid = f.reshape(side, side, -1)
            nbr = _neighbor_mean(grid, keep.reshape(side, side))
            f = np.concatenate([grid, nbr], axis=2).reshape(side * side, -1)
        if drop_padding:
            f, l = f[keep], l[keep]
            kept_patch_indices = np.flatnonzero(keep)
        else:
            kept_patch_indices = np.arange(len(l))
        Xs.append(f)
        ys.append(l)
        if return_metadata:
            n = len(l)
            tile_indices.append(np.full(n, tile_idx, dtype=np.int32))
            patch_indices.append(kept_patch_indices.astype(np.int16))
            sample_names.append(np.full(n, item["sample_name"], dtype=object))
            tile_names.append(np.full(n, item["tile_name"], dtype=object))

    X, y = np.vstack(Xs), np.concatenate(ys)
    if not return_metadata:
        return X, y
    metadata = {
        "tile_index": np.concatenate(tile_indices),
        "patch_index": np.concatenate(patch_indices),
        "sample_name": np.concatenate(sample_names),
        "tile_name": np.concatenate(tile_names),
    }
    return X, y, metadata


# --------------------- whole-tile features (routed) -------------------------
def canny_edge_features(dataset, stain_normalize=True):
    """Per-tile Canny edges (image edges not in the mask), with the padding-border
    frame removed. Returns (N, 224, 224) bool."""
    out = []
    for item in tqdm(dataset, desc="edges"):
        img = np.transpose(item["image"], (1, 2, 0)).astype(np.float32)
        if img.max() > 1.0:
            img = img / img.max()
        if stain_normalize:
            img = macenko_normalize(img)
        image2d = img[:, :, 0]
        mask = item["instance_mask"].astype(float)
        edges = canny(image2d)
        edges_mask = canny(mask)
        clean = (edges ^ edges_mask) & edges
        # zero out edges outside the tissue region (removes the padding frame)
        t, b, l, r = content_bbox(item["image"])
        keep = np.zeros_like(clean)
        keep[t:b, l:r] = clean[t:b, l:r]
        out.append(keep)
    return np.array(out)


def tile_hog_features(dataset, stain_normalize=True, orientations=9,
                      pixels_per_cell=(8, 8), cells_per_block=(2, 2)):
    """Whole-tile HOG descriptor per tile, computed on the stain-normalized image.
    Returns (N, D) float."""
    out = []
    for item in tqdm(dataset, desc="hog"):
        img = np.transpose(item["image"], (1, 2, 0)).astype(np.float32)
        if img.max() > 1.0:
            img = img / img.max()
        if stain_normalize:
            img = macenko_normalize(img)
        out.append(hog(img, orientations=orientations, pixels_per_cell=pixels_per_cell,
                       cells_per_block=cells_per_block, visualize=False, channel_axis=-1))
    return np.array(out)
