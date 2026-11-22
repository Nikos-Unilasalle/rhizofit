"""Binary-mask utilities used by the segmentation.

Masks are uint8 images with 0 (out) and 255 (in), the convention of OpenCV.
"""
import cv2
import numpy as np


def to_u8(mask):
    """Boolean array to a 0/255 uint8 mask."""
    return np.asarray(mask, bool).astype(np.uint8) * 255


def gray(img):
    """Single-channel version of a BGR or grey image."""
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def adaptive_threshold(img, block_size, c, bright=False):
    """Gaussian adaptive threshold. Marks dark pixels (walls), or bright ones when `bright`."""
    block_size = max(3, int(block_size)) | 1
    kind = cv2.THRESH_BINARY if bright else cv2.THRESH_BINARY_INV
    return cv2.adaptiveThreshold(gray(img), 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, kind, block_size, int(c))


def triangle_dark(img, offset):
    """Pixels at or below the triangle threshold shifted by `offset` (dark objects on a bright slide)."""
    g = gray(img)
    t, _ = cv2.threshold(g.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
    return ((g <= float(t) + offset).astype(np.uint8)) * 255


def disc(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def opening(mask, size, iterations=1):
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, disc(size), iterations=iterations)


def closing(mask, size, iterations=1):
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, disc(size), iterations=iterations)


def fill_holes(mask):
    """Every hole of the mask filled (outer contours drawn solid)."""
    binary = (gray(mask) > 127).astype(np.uint8) * 255
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    filled = np.zeros_like(binary)
    cv2.drawContours(filled, contours, -1, 255, -1)
    return filled


def fill_enclosed_holes(mask):
    """Fill the holes that are no larger than the component around them.

    A ring of lumens therefore keeps its large inside empty, while small gaps inside a lumen
    are closed.
    """
    binary = (gray(mask) > 127).astype(np.uint8) * 255
    fg = (binary > 0).astype(np.uint8)
    _, labels = cv2.connectedComponents(fg, connectivity=8)
    comp_area = np.bincount(labels.ravel())
    n_holes, holes, stats, _ = cv2.connectedComponentsWithStats(1 - fg, connectivity=4)
    h, w = fg.shape
    filled = binary.copy()
    for k in range(1, n_holes):
        x, y, bw, bh, area = stats[k]
        if x == 0 or y == 0 or x + bw == w or y + bh == h:
            continue   # touches the image border: background, not a hole
        hole = holes[y:y + bh, x:x + bw] == k
        y0, x0 = max(0, y - 1), max(0, x - 1)
        pad = np.zeros((min(h, y + bh + 1) - y0, min(w, x + bw + 1) - x0), bool)
        pad[y - y0:y - y0 + bh, x - x0:x - x0 + bw] = hole
        rim = cv2.dilate(pad.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        around = labels[y0:y0 + pad.shape[0], x0:x0 + pad.shape[1]][rim & ~pad]
        around = around[around > 0]
        if around.size and area <= comp_area[np.bincount(around).argmax()]:
            filled[y:y + bh, x:x + bw][hole] = 255
    return filled


def keep_largest(mask):
    """Largest 8-connected component of the mask."""
    binary = (gray(mask) > 0).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n < 2:
        return np.zeros_like(binary)
    largest = 1 + np.argsort(stats[1:, cv2.CC_STAT_AREA])[::-1][:1]   # ties: the last label wins
    return np.isin(labels, largest).astype(np.uint8) * 255


def select_by_marker(mask, marker):
    """The 4-connected components of `mask` that touch the `marker` mask."""
    binary = (gray(mask) > 0).astype(np.uint8)
    n, labels = cv2.connectedComponents(binary, connectivity=4)
    touched = np.zeros(n, bool)
    touched[np.unique(labels[gray(marker) > 0])] = True
    touched[0] = False
    return touched[labels].astype(np.uint8) * 255


def discs_at(points, shape, radius):
    """Mask of filled discs centred on the (cx, cy) of each point dictionary."""
    out = np.zeros(shape[:2], np.uint8)
    for p in points or []:
        cv2.circle(out, (int(round(float(p['cx']))), int(round(float(p['cy'])))), radius, 255, -1)
    return out


def component_areas(mask, min_area, max_area=500000):
    """Areas of the 4-connected components between `min_area` and `max_area` pixels."""
    _, binary = cv2.threshold(gray(mask), 128, 255, cv2.THRESH_BINARY)
    _, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=4)
    return [int(a) for a in stats[1:, cv2.CC_STAT_AREA] if min_area <= a <= max_area]
