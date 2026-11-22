"""Segmentation of a cross-section: section outline, cell walls, cells, stele and vessel candidates.

All pixel sizes below assume the working scale set by `rhizofit.io` (root about 766 px across).
"""
import cv2
import numpy as np

from . import cells as C
from . import masks as M
from . import radial as RA

SEARCHES = ('stele', 'whole')   # vessel candidates looked for inside the stele, or over the section


def _polarise(gray):
    """Grey image with a bright slide: inverted when the most frequent tone is darker than the mean."""
    smooth = cv2.GaussianBlur(gray, (0, 0), 4)
    hist = np.bincount(smooth.astype(np.uint8).ravel(), minlength=256)
    return gray if int(np.argmax(hist)) >= float(smooth.mean()) else cv2.bitwise_not(gray)


def _section(pol):
    """The root section: dark object on the slide, closed, filled, opened, largest component."""
    blurred = cv2.GaussianBlur(pol, (15, 15), 0)
    mask = M.triangle_dark(blurred, offset=-30)
    mask = M.closing(mask, 31)
    mask = M.fill_holes(mask)
    mask = M.opening(mask, 25, iterations=2)
    return M.keep_largest(mask)


def segment(image, section=None):
    """Segment a BGR image at working scale.

    `section` (bool array) replaces the thresholded section outline. Returns a dict with the
    image, its polarised grey version, the section, the cell labels and their display image,
    the ridge display image, the median cell lumen area, the stele mask and the vessel
    candidates of each search.
    """
    pol = _polarise(M.gray(image))
    sec = _section(pol) if section is None else M.to_u8(np.asarray(section) > 0)
    inside = sec > 0

    walls = M.adaptive_threshold(pol, 41, 1)
    bright_lumens = M.adaptive_threshold(pol, 71, -8, bright=True)
    walls_b = M.adaptive_threshold(cv2.medianBlur(pol, 3), 31, 0)
    ridge, ridge_vis = C.ridge_map(pol, inside)
    lumens = M.opening(sec & ~walls, 5)

    tess_cells, tess_labels = C.tessellate(ridge, inside)
    walls_a = M.adaptive_threshold(ridge_vis, 31, -2, bright=True)
    labels, interiors, cells_vis = C.cells_from_walls(walls_a > 0, walls_b > 0, inside, tess_labels, pol)

    lumen_areas = M.component_areas(lumens, min_area=30)
    lumen_median = float(np.median(lumen_areas)) if lumen_areas else 0.0

    position0, items0 = RA.radial_coordinates(sec, tess_cells)
    core0, _ = RA.size_zoning(items0, position0)
    position, items = RA.radial_coordinates(sec, tess_cells, centre_mask=core0)
    core, outliers = RA.size_zoning(items, position)
    ring = RA.stele_outline(pol, core, sec)
    stele = (ring & sec) if ring is not None else np.zeros_like(sec)
    marks = M.discs_at(outliers, image.shape, radius=2)

    shared = {'bright_lumens': bright_lumens, 'lumens': lumens, 'interiors': M.to_u8(interiors),
              'core': core if core is not None else np.zeros_like(sec), 'marks': marks}
    candidates = {s: _vessel_candidates(stele if s == 'stele' else sec, **shared) for s in SEARCHES}
    return {'image': image, 'polarised': pol, 'section': sec, 'labels': labels, 'cells_vis': cells_vis,
            'ridge_vis': ridge_vis, 'lumen_median': lumen_median, 'vessel_floor': 2 * lumen_median,
            'stele': stele, 'candidates': candidates}


def _vessel_candidates(region, bright_lumens, lumens, interiors, core, marks):
    """Large lumens that may be metaxylem vessels, inside `region`.

    Two sources are merged: bright lumens (opened) and cell interiors, each kept when it touches
    a cell flagged as much larger than its neighbours along the radius.
    """
    bright = M.opening(bright_lumens & region, 7)
    filled = M.fill_enclosed_holes(lumens & region)
    marked_cells = M.select_by_marker(interiors & (region | core), marks)
    vessels = M.select_by_marker(filled, bright | marks)
    return vessels | marked_cells
