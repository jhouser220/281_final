"""Preprocessing: Macenko H&E stain normalization and padding handling.

The tiles were padded to a uniform 224x224, so every tile carries a
constant-valued border of varying width. These helpers detect the true tissue
region (independent of fill value) and re-render each tile against a fixed
reference stain so color features are comparable across slides.
"""
import numpy as np

PATCH = 16          # 224 / 16 = 14 -> 196 patches per tile

# ----------------------- Macenko stain normalization ------------------------
_HE_REF = np.array([[0.5626, 0.2159], [0.7201, 0.8012], [0.4062, 0.5581]])
_MAXC_REF = np.array([1.9705, 1.0308])


def macenko_normalize(img01, Io=240, alpha=1, beta=0.15):
    """Re-render an H&E RGB tile (float in [0, 1]) against a fixed reference stain.

    Falls back to the input when a tile has too little tissue or the estimate is
    degenerate, so it is always safe to call.
    """
    try:
        img = (np.clip(img01, 0, 1) * 255).astype(np.float32)
        h, w, _ = img.shape
        OD = -np.log((img.reshape(-1, 3) + 1.0) / Io)
        ODhat = OD[~np.any(OD < beta, axis=1)]
        if ODhat.shape[0] < 50:
            return img01
        _, eigvecs = np.linalg.eigh(np.cov(ODhat.T))
        proj = ODhat.dot(eigvecs[:, 1:3])
        phi = np.arctan2(proj[:, 1], proj[:, 0])
        minP, maxP = np.percentile(phi, alpha), np.percentile(phi, 100 - alpha)
        v1 = eigvecs[:, 1:3].dot(np.array([np.cos(minP), np.sin(minP)]))
        v2 = eigvecs[:, 1:3].dot(np.array([np.cos(maxP), np.sin(maxP)]))
        HE = np.array([v1, v2]).T if v1[0] > v2[0] else np.array([v2, v1]).T
        C = np.linalg.lstsq(HE, OD.T, rcond=None)[0]
        maxC = np.percentile(C, 99, axis=1)
        maxC[maxC == 0] = 1.0
        C = C / maxC[:, None] * _MAXC_REF[:, None]
        Inorm = Io * np.exp(-_HE_REF.dot(C))
        return (np.clip(Inorm, 0, 255).T.reshape(h, w, 3) / 255.0).astype(np.float32)
    except (np.linalg.LinAlgError, ValueError):
        return img01


# ------------------------------- padding ------------------------------------
def content_bbox(image_chw, tol=1e-3):
    """(top, bottom, left, right) content bounds, trimming constant-valued padding
    rows/cols inward from each edge. Fill-value agnostic."""
    img = np.transpose(image_chw, (1, 2, 0)).astype(np.float32)
    if img.max() > 1.0:
        img = img / img.max()
    H, W, _ = img.shape
    row_const = (img.reshape(H, -1).max(1) - img.reshape(H, -1).min(1)) < tol
    col_const = (img.transpose(1, 0, 2).reshape(W, -1).max(1)
                 - img.transpose(1, 0, 2).reshape(W, -1).min(1)) < tol
    top = 0
    while top < H and row_const[top]:
        top += 1
    bottom = H
    while bottom > top and row_const[bottom - 1]:
        bottom -= 1
    left = 0
    while left < W and col_const[left]:
        left += 1
    right = W
    while right > left and col_const[right - 1]:
        right -= 1
    return top, bottom, left, right


def border_widths(image_chw, tol=1e-3):
    """Padding thickness on each side: (top, bottom, left, right)."""
    H, W = image_chw.shape[1], image_chw.shape[2]
    t, b, l, r = content_bbox(image_chw, tol)
    return t, H - b, l, W - r


def valid_patch_mask(image_chw, patch=PATCH, tol=1e-3, min_content=0.5):
    """Boolean vector (row-major, matching patch_features_for_tile order) marking
    patches whose overlap with the tissue region is >= min_content."""
    t, b, l, r = content_bbox(image_chw, tol)
    H, W = image_chw.shape[1], image_chw.shape[2]
    mask = []
    for rr in range(0, H - patch + 1, patch):
        for cc in range(0, W - patch + 1, patch):
            ov_r = max(0, min(rr + patch, b) - max(rr, t))
            ov_c = max(0, min(cc + patch, r) - max(cc, l))
            mask.append((ov_r * ov_c) / (patch * patch) >= min_content)
    return np.asarray(mask, bool)
