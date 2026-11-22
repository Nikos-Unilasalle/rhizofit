"""Cell walls and cell lumens.

Two complementary segmentations are combined:

* a watershed of the ridge (wall) map, whose basins are kept when their outline lies on real
  walls (`tessellate`);
* the lumens left between thresholded walls, once the walls are thinned to a constant width
  (`cells_from_walls`). They fill in the cells the first one missed.
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import measure, morphology, segmentation
from skimage.filters import sato
from skimage.morphology import h_minima

K3 = np.ones((3, 3), np.uint8)


def ridge_map(gray, inside, sigma_min=1.0, sigma_max=4.0, n_scales=4, norm_radius=15, floor_pct=40):
    """Dark-ridge response (Sato filter) normalised by its local level.

    A faint wall in a pale area then counts as much as a strong wall in a dark one. The floor (a
    percentile of the local level inside the section) keeps flat areas from having their noise
    amplified. Returns (ridge strength, 8-bit display image).
    """
    g = gray.astype(np.float32)
    sigmas = np.linspace(sigma_min, max(sigma_max, sigma_min), max(1, n_scales))
    r = sato(g, sigmas=sigmas, black_ridges=True).astype(np.float32)
    loc = cv2.GaussianBlur(r, (0, 0), norm_radius)
    ref = loc[inside] if inside.any() else loc
    floor = max(float(np.percentile(ref, floor_pct)), 1e-6)
    r = r / np.maximum(loc, floor)
    r[~inside] = 0
    top = float(np.percentile(r[r > 0], 99)) if (r > 0).any() else 1.0
    vis = (np.clip(r / max(top, 1e-6), 0, 1) * 255).astype(np.uint8)
    return r, vis


def _edges(lab):
    """Pixels next to another label, on both sides of every boundary (the image frame included)."""
    lf = lab.astype(np.float32)
    lo = cv2.erode(lf, K3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    hi = cv2.dilate(lf, K3, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return (lo != lf) | (hi != lf)


def outline(lab):
    """One-pixel cell outlines: the side with the lower label, plus the outer rim."""
    lf = lab.astype(np.float32)
    return (lab > 0) & ((cv2.dilate(lf, K3) != lf) | (cv2.erode(lf, K3) == 0))


def _closure(wall, lab, edge, level, ratio):
    """Share of each basin's outline that lies on a wall: stronger than `level` and than `ratio`
    times the basin's own interior minimum."""
    n = int(lab.max())
    idx = np.arange(1, n + 1)
    floor = np.zeros(n + 1, np.float32)
    floor[1:] = ndi.minimum(wall, lab, idx)
    on_wall = edge & (wall > np.maximum(ratio * floor[lab], level))
    e_lab = np.where(edge, lab, 0)
    out = np.zeros(n + 1)
    out[1:] = ndi.sum(on_wall, e_lab, idx) / np.maximum(ndi.sum(edge, e_lab, idx), 1)
    return out


def tessellate(ridge, region, smooth=1.0, depth=0.3, wall_level=0.7, wall_ratio=3.0,
               min_closure=0.8, min_solidity=0.85, min_area=15):
    """Cells as watershed basins of the ridge map, seeded at its h-minima.

    A basin is kept as a cell when at least `min_closure` of its outline lies on a wall and it
    is compact. Returns (cells, labels of the kept cells), where each cell is a dict with its
    centroid, area, equivalent radius and closure score.
    """
    wall = cv2.GaussianBlur(ridge.astype(np.float32), (0, 0), smooth) if smooth > 0 else ridge
    seeds = h_minima(wall, depth).astype(bool) & region
    lab = segmentation.watershed(wall, ndi.label(seeds)[0], mask=region).astype(np.int32)
    closure = _closure(wall, lab, _edges(lab), wall_level, wall_ratio)
    keep = np.zeros(int(lab.max()) + 1, bool)
    cells = []
    for p in measure.regionprops(lab):
        if closure[p.label] < min_closure or p.area < min_area or p.solidity < min_solidity:
            continue
        keep[p.label] = True
        cy, cx = p.centroid
        cells.append({'cx': float(cx), 'cy': float(cy), 'area': float(p.area),
                      'radius': float(np.sqrt(p.area / np.pi)), 'score': float(closure[p.label]),
                      'label': int(p.label)})
    return cells, np.where(keep[lab], lab, 0)


def _thin(walls, region, min_size=15):
    """Walls reduced to their centre line and redrawn 3 px wide: thick and thin walls cut the
    lumens alike."""
    w = morphology.remove_small_objects(walls & region, max_size=min_size)
    return cv2.dilate(morphology.skeletonize(w).astype(np.uint8), K3) > 0


def _lumens(walls, region, min_area, max_area, min_solidity):
    """Labels of the compact spaces of plausible size enclosed by the walls."""
    lum = cv2.morphologyEx((region & ~walls).astype(np.uint8), cv2.MORPH_OPEN,
                           cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))) > 0
    holes = ndi.binary_fill_holes(lum) & ~lum
    small, n = ndi.label(holes)
    if n:
        sizes = ndi.sum(holes, small, np.arange(1, n + 1))
        lum |= np.isin(small, np.where(sizes <= 40)[0] + 1)
    lab = measure.label(lum, connectivity=1)
    ok = np.zeros(lab.max() + 1, bool)
    for r in measure.regionprops(lab):
        ok[r.label] = min_area <= r.area < max_area and r.solidity > min_solidity
    return np.where(ok[lab], lab, 0).astype(np.int32)


def _keep_bright(lab, gray, min_contrast):
    """Lumens brighter than the 2-px ring of wall around them by at least `min_contrast` grey
    levels (median against median). A dark space between thick walls is not a cell."""
    n = int(lab.max())
    if n == 0:
        return lab
    idx = np.arange(1, n + 1)
    ring = segmentation.expand_labels(lab, 2)
    ring[lab > 0] = 0
    inner = ndi.median(gray, lab, idx)
    outer = ndi.median(gray, ring, idx)
    ok = np.zeros(n + 1, bool)
    ok[1:] = (np.asarray(inner) - np.asarray(outer)) >= min_contrast
    return np.where(ok[lab], lab, 0)


def _add_new(base, extra, overlap):
    """Add the objects of `extra` that overlap `base` by less than `overlap` of their area (on
    free pixels only, with new labels)."""
    out = base.copy()
    nxt = int(out.max()) + 1
    for r in measure.regionprops(extra):
        sl = r.slice
        m = extra[sl] == r.label
        if (base[sl][m] > 0).mean() < overlap:
            out[sl][m & (out[sl] == 0)] = nxt
            nxt += 1
    return out


def cells_from_walls(walls, walls_2, region, existing, gray, min_area=12, max_area=6000,
                     min_solidity=0.82, overlap=0.1, footprint=2, min_contrast=10):
    """Complete the `existing` cell labels with the lumens enclosed by two wall maps.

    The lumens of the second wall map are added where the first found none; dark lumens are
    dropped; each lumen grows by `footprint` px into its wall. Returns (labels, cell interiors
    without their outline, display image).
    """
    found = _lumens(_thin(walls, region), region, min_area, max_area, min_solidity)
    found = _add_new(found, _lumens(_thin(walls_2, region), region, min_area, max_area, min_solidity), overlap)
    found = _keep_bright(found, gray.astype(np.float32), min_contrast)
    found = segmentation.expand_labels(found, footprint) * region
    base = np.where(region, np.clip(existing, 0, None), 0).astype(np.int32)
    lab = _add_new(base, found, overlap)
    return lab, (lab > 0) & ~outline(lab), render_cells(lab, region)


def _hatch(shape, step=8):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
    return ((xx + yy) % step) == 0


def render_cells(lab, region):
    """Cell outlines in dark grey on white; the section left without cells hatched in grey."""
    h, w = lab.shape
    resolved = lab > 0
    edge = outline(lab)
    unresolved = region & ~resolved
    vis = np.full((h, w, 3), 255, np.uint8)
    vis[unresolved] = (236, 236, 236)
    vis[unresolved & _hatch((h, w))] = (175, 175, 175)
    vis[edge] = (40, 40, 40)
    return vis
