"""Number of cells per tissue zone.

Outside the stele, cells are counted by territory density. Each segmented cell owns a
territory, its lumen grown by about a quarter of a cell diameter, so that the territories of
neighbouring cells tile the tissue, walls included. The density of cells per unit of territory
is applied to the part of the zone that no territory covers:

    N_zone = N_obs + A_uncovered x N_obs / A_territories

Walls are counted on both sides of the ratio, so no wall-thickness correction is needed. In the
cortex, uncovered regions larger than LACUNA_CELLS cells are aerenchyma and are left empty.

In the stele, cells are a few pixels wide and their walls are often open in the image, so they
are counted by their lumens instead (`stele_census`).
"""
import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.stats import gaussian_kde
from skimage.measure import regionprops
from skimage.morphology import h_maxima
from skimage.segmentation import expand_labels, watershed

TERRITORY_GROWTH = 0.25   # territory = lumen grown by this x the zone's median cell diameter
LACUNA_CELLS = 3.0        # uncovered cortex regions holding more cells than this are lacunae


def _centroid_ids(labels):
    n = int(labels.max())
    area = np.bincount(labels.ravel(), minlength=n + 1)
    ys, xs = np.indices(labels.shape)
    cy = np.bincount(labels.ravel(), ys.ravel(), minlength=n + 1) / np.maximum(area, 1)
    cx = np.bincount(labels.ravel(), xs.ravel(), minlength=n + 1) / np.maximum(area, 1)
    ids = np.nonzero(area[1:])[0] + 1
    return ids, area, np.round(cy[ids]).astype(int), np.round(cx[ids]).astype(int)


def _growth(labels, sel):
    """Territory growth (px) of the observed cells `sel`: TERRITORY_GROWTH x their median diameter."""
    area = np.bincount(np.asarray(labels).ravel())
    return max(2, int(TERRITORY_GROWTH * 2 * np.sqrt(np.median(area[sel]) / np.pi)))


def _territories(labels, zone, vessels):
    """(observed cell ids, territory mask, cells per territory pixel) of one zone; None without cells."""
    labels = np.asarray(labels)
    zone = np.asarray(zone, bool) & ~np.asarray(vessels, bool)
    ids, area, r, c = _centroid_ids(labels)
    sel = ids[zone[r, c] & ~np.asarray(vessels, bool)[r, c]]
    if len(sel) == 0:
        return None
    own = np.where(np.isin(labels, sel), labels, 0)
    territory = (expand_labels(own, distance=_growth(labels, sel)) > 0) & zone
    return sel, territory, len(sel) / max(int(territory.sum()), 1)


def _lacunae(uncovered, density):
    """Uncovered regions holding more than LACUNA_CELLS cells at the zone's density."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(uncovered.astype(np.uint8))
    big = np.zeros(n, bool)
    big[1:] = stats[1:, cv2.CC_STAT_AREA] * density > LACUNA_CELLS
    return big[lab]


def lacuna_mask(labels, zone, vessels):
    """Lacunae of one zone: regions no cell territory covers, larger than LACUNA_CELLS cells.

    Used for the census, the aerenchyma fraction and the figure alike.
    """
    t = _territories(labels, zone, vessels)
    if t is None:
        return np.zeros(np.asarray(zone).shape, bool)
    _, territory, density = t
    zone = np.asarray(zone, bool) & ~np.asarray(vessels, bool)
    lac = _lacunae(zone & ~territory, density)
    if not lac.any():
        return lac
    # extend each lacuna up to the cells around it (the territory rim it lost)
    free = zone & (np.asarray(labels) <= 0)
    n, lab = cv2.connectedComponents(free.astype(np.uint8), connectivity=4)
    keep = np.zeros(n, bool)
    keep[np.unique(lab[lac])] = True
    keep[0] = False
    grown = expand_labels(lac.astype(np.int32), distance=_growth(labels, t[0])) > 0
    return lac | (grown & keep[lab])


def zone_census(labels, zone, vessels, keep_lacunae=False):
    """(observed, estimated total, uncovered area kept as lacunae) for one zone mask."""
    t = _territories(labels, zone, vessels)
    if t is None:
        return 0, 0, 0
    sel, territory, density = t
    zone = np.asarray(zone, bool) & ~np.asarray(vessels, bool)
    uncovered = zone & ~territory
    lacunae = 0
    if keep_lacunae:
        lac = lacuna_mask(labels, zone, vessels)
        uncovered &= ~lac
        lacunae = int(lac.sum())
    return len(sel), int(round(len(sel) + uncovered.sum() * density)), lacunae

# ----------------------------------------------------------------------------- stele: one cell per lumen
#
# The smoothed image is cut into basins, one per brightness maximum deeper than LUMEN_DEPTH
# (watershed of the inverted image); each basin is one cell. Two lumens whose common wall is too
# faint share a basin, which is then not convex: a basin of solidity below CLUMP_SOLIDITY holds as
# many cells as its area holds typical cells. The typical cell is the mode of the basin sizes of
# the zone, read on log areas so that neither merged basins nor fragments move it.

LUMEN_SMOOTHING_PX = 1.2   # working px: removes sensor noise, keeps lumens a few px wide
LUMEN_DEPTH = 2.0          # grey levels a lumen stands above the wall separating it from its neighbour
CLUMP_SOLIDITY = 0.88      # a basin less convex than this holds several cells
MIN_BASINS = 8             # below this the size distribution has no readable peak
INSIDE_SHARE = 0.5         # a basin belongs to the zone that holds at least half of it


def lumen_basins(gray, region):
    """Label map of the basins of `region` (bool), one per lumen; 0 outside."""
    region = np.asarray(region, bool)
    smooth = cv2.GaussianBlur(np.asarray(gray, np.float32), (0, 0), LUMEN_SMOOTHING_PX)
    markers, _ = ndi.label(h_maxima(smooth, LUMEN_DEPTH) & region)
    return watershed(-smooth, markers, mask=region)


def typical_area(areas):
    """Peak of the distribution of basin sizes (px), read on the log of the areas."""
    log_a = np.log(np.asarray(areas, float))
    if np.ptp(log_a) == 0:
        return float(np.exp(log_a[0]))
    x = np.linspace(log_a.min(), log_a.max(), 400)
    return float(np.exp(x[int(np.argmax(gaussian_kde(log_a)(x)))]))


def basin_shapes(basins):
    """{label: (area, solidity)} of every basin."""
    return {p.label: (float(p.area), float(p.solidity)) for p in regionprops(np.asarray(basins))}


def stele_census(basins, zone, vessels, shapes=None, **_):
    """(basins of the zone, estimated cells, 0), in the same form as `zone_census`."""
    basins = np.asarray(basins)
    zone = np.asarray(zone, bool) & ~np.asarray(vessels, bool)
    shapes = basin_shapes(basins) if shapes is None else shapes
    ids, inside = np.unique(basins[zone], return_counts=True)
    own = [i for i, n in zip(ids, inside) if i > 0 and n >= INSIDE_SHARE * shapes[i][0]]
    if not own:
        return 0, 0, 0
    area = np.array([shapes[i][0] for i in own])
    solidity = np.array([shapes[i][1] for i in own])
    cells = np.ones(len(own))
    if len(own) >= MIN_BASINS:
        clump = solidity < CLUMP_SOLIDITY
        cells[clump] = np.maximum(1, np.round(area[clump] / typical_area(area)))
    return len(own), int(cells.sum()), 0
