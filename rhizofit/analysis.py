"""Analysis of one root cross-section: from the image to the cell census of each tissue."""
from functools import partial

import cv2
import numpy as np

from . import anchor as AN
from . import boundaries as B
from . import cell_files as CF
from . import census as CS
from . import damage as D
from . import lacunae as LC
from . import photometry as PH
from . import recovery as RC
from . import render as RD
from . import segmentation as SG
from . import vessels as V

ZONES = ('pith', 'vascular', 'endo', 'inner_cortex', 'outer_cortex', 'rhizodermis')
ZONE_MASKS = ('pith_mask', 'vascular_mask', 'endodermis_mask', 'inner_cortex_mask', 'outer_cortex_mask',
              'rhizodermis_mask')
STELE_ZONES = ('pith', 'vascular')   # counted by their lumens
CORTEX_ZONES = ('inner_cortex', 'outer_cortex')

WORKING_ROOT_DIAMETER_PX = 766.0  # every image is resampled so that the root spans this many pixels
MIN_ROOT_DIAMETER_PX = 150
MIN_SIDE_PX = 256
SCALE_TOLERANCE = 0.02            # no resampling within 2 % of the working size
MAX_ANCHOR_OFFSET = 0.5           # anchor centre farther than this from the section centre (in section radii)
STELE_ONLY_RATIO = 0.33           # dark region smaller than this share of the section: only the stele is dark
MIN_DENSITY_CELLS = 10            # fewer segmented cells than this give no usable density
CENTRAL_VESSEL_MIN = 4.0          # a single central vessel is at least this many median cell lumens
CENTRAL_DOMINANCE = 2.0           # ... and at least twice the next largest lumen of the stele


STAGES = ('Segmenting the section', 'Measuring tissue boundaries', 'Counting cells', 'Drawing figures')


def report_stage(progress, stage, fraction=0.0):
    """Call `progress(stage name, fraction)` if a callback is given."""
    if progress is not None:
        progress(STAGES[stage], float(fraction))


class AnalysisError(RuntimeError):
    """The image cannot be analysed; the message is meant for the user."""


# ----------------------------------------------------------------------------- image preparation

def read_image(path):
    """8-bit BGR image (alpha flattened on white, 16-bit rescaled)."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise AnalysisError('This file could not be read as an image (use PNG, JPEG, TIFF or WebP).')
    if img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        alpha = img[..., 3:4].astype(np.float32) / 255
        img = (img[..., :3] * alpha + 255 * (1 - alpha)).astype(np.uint8)
    if min(img.shape[:2]) < MIN_SIDE_PX:
        raise AnalysisError(f'The image is too small (at least {MIN_SIDE_PX} px per side is needed).')
    return img


def _largest_filled(mask):
    """Largest region of `mask` with its holes filled (uint8 0/1), or None."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(np.asarray(mask).astype(np.uint8))
    if n < 2:
        return None
    region = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    cnts, _ = cv2.findContours(region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(region)
    cv2.drawContours(filled, cnts, -1, 1, -1)
    return filled


def _equivalent_diameter(region):
    return 0.0 if region is None else float(2 * np.sqrt(region.sum() / np.pi))


def dark_and_textured(img):
    """(dark region, textured region) of the image, each its largest region with holes filled.

    The dark region is what is darker than the slide (Otsu threshold after a smoothing
    proportional to the image size); the textured region is everything but the slide.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (0, 0), max(gray.shape) / 200)
    _, dark = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    return _largest_filled(dark > 0), _largest_filled(~PH.backdrop_mask(gray))


def thin_walled(dark, textured):
    """True when only the stele is dark: a pale, thin-walled cortex around a dark stele."""
    return _equivalent_diameter(dark) < STELE_ONLY_RATIO * _equivalent_diameter(textured)


def root_diameter_px(img):
    """Equivalent diameter (px) of the root.

    The root is the dark region on the slide, unless only the stele is dark (pale, thin-walled
    cortex), in which case it is the textured region.
    """
    dark, textured = dark_and_textured(img)
    if dark is None:
        raise AnalysisError('No root section was found in the image.')
    return _equivalent_diameter(textured if thin_walled(dark, textured) else dark)


def prepare(img, scale=None):
    """Correct the photometry and resample the image to the working scale.

    Returns (working image, scale in working px per original px, photometry report). A given
    `scale` is applied as is.
    """
    img, photometry = PH.normalise(img)
    if scale is None:
        diameter = root_diameter_px(img)
        if diameter < MIN_ROOT_DIAMETER_PX:
            raise AnalysisError(f'The root is too small in the image ({diameter:.0f} px across; '
                                f'at least {MIN_ROOT_DIAMETER_PX} px are needed).')
        scale = WORKING_ROOT_DIAMETER_PX / diameter
        if abs(scale - 1) <= SCALE_TOLERANCE:
            scale = 1.0
    if scale != 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    return img, float(scale), photometry


# ----------------------------------------------------------------------------- anchor

def central_vessel(candidates, stele, lumen_area):
    """Mask of a single central metaxylem vessel, or None.

    The vessel is the largest candidate centred in the stele, if it is at least CENTRAL_VESSEL_MIN
    median cell lumens and CENTRAL_DOMINANCE times the next largest one (roots with one large
    central vessel, such as wheat, rather than a ring).
    """
    n, lab, stats, cent = cv2.connectedComponentsWithStats((np.asarray(candidates) > 0).astype(np.uint8))
    stele = np.asarray(stele) > 0
    inside = [i for i in range(1, n) if stele[int(round(cent[i][1])), int(round(cent[i][0]))]]
    if not inside:
        return None
    areas = sorted(((stats[i, cv2.CC_STAT_AREA], i) for i in inside), reverse=True)
    best_area, best = areas[0]
    if best_area < CENTRAL_VESSEL_MIN * lumen_area:
        return None
    if len(areas) > 1 and best_area < CENTRAL_DOMINANCE * areas[1][0]:
        return None
    return lab == best


def stele_edge_rho(stele, ell):
    """Median rho along the outline of the stele (the endodermis/cortex boundary)."""
    cnts, _ = cv2.findContours(np.asarray(stele).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(cnts, key=cv2.contourArea)[:, 0, :]
    rho = B.rho_field(np.asarray(stele).shape, ell)
    return float(np.median(rho[pts[:, 1], pts[:, 0]]))


def anchor_offset(section, ell):
    """Distance from the section centroid to the anchor centre, in equivalent section radii.

    A polyarch metaxylem ring lies near the centre of the section; a ring found far from it is
    made of other large lumens.
    """
    ys, xs = np.nonzero(section)
    radius = np.sqrt(len(ys) / np.pi)
    return float(np.hypot(ell[0] - xs.mean(), ell[1] - ys.mean()) / radius)


def _vessel_floor(seg):
    """Smallest vessel area (px): twice the median cell lumen, or the default floor."""
    return float(seg['vessel_floor']) if seg['vessel_floor'] else float(B.MIN_VESSEL_AREA)


def _lumen_area(seg):
    if not seg['lumen_median']:
        raise AnalysisError('No cell lumen was segmented: the vessel ring cannot be judged.')
    return float(seg['lumen_median'])


def _section_of(seg):
    section = np.asarray(seg['section']) > 0
    if not section.any():
        raise AnalysisError('No root section was found in the image.')
    return section


def _boundaries(gray, section, mx, min_vessel, n_boot, stele_edge=None):
    try:
        bounds, masks, ell, prof = B.measure_boundaries(gray, section, mx, n_boot=n_boot, min_vessel_area=min_vessel,
                                                        stele_edge=stele_edge)
    except ValueError as exc:
        raise AnalysisError(f'Tissue boundaries could not be measured ({exc}).') from exc
    if anchor_offset(section, ell) > MAX_ANCHOR_OFFSET:
        raise AnalysisError('No metaxylem ring was found around the centre of the section. RhizoFit needs a '
                            'ring of at least three large metaxylem vessels (polyarch stele, as in maize, rice '
                            'or sorghum), or a single large central vessel in a dark stele (as in wheat).')
    return bounds, masks, ell, prof


def _polyarch_anchor(seg, n_boot):
    section = _section_of(seg)
    min_vessel = _vessel_floor(seg)
    best = AN.best_anchor(seg['candidates'], _lumen_area(seg), min_vessel, seg['section'])
    if best is None:
        raise AnalysisError('No metaxylem ring was detected: no three large round lumens lie on a circle.')
    anchor = {'search': best['search'], 'count': best['count'], **best['criteria']}
    gray = cv2.cvtColor(seg['image'], cv2.COLOR_BGR2GRAY)
    return (section, best['mask'], min_vessel, anchor, gray) + _boundaries(gray, section, best['mask'], min_vessel, n_boot)


def _central_vessel_anchor(seg, stele, n_boot):
    mx = central_vessel(seg['candidates']['whole'], stele, _lumen_area(seg))
    if mx is None:
        return None
    section = _section_of(seg)
    min_vessel = _vessel_floor(seg)
    edge = stele_edge_rho(stele, B.anchor_ellipse(mx))
    gray = cv2.cvtColor(seg['image'], cv2.COLOR_BGR2GRAY)
    return (section, mx, min_vessel, {'search': 'central vessel', 'count': 1}, gray) + \
        _boundaries(gray, section, mx, min_vessel, n_boot, edge)


def _segment_and_anchor(work, n_boot, progress=None):
    """Segmentation and metaxylem anchor. Falls back to a single central vessel when no ring is
    found and the section looks like a thin-walled root with a dark stele."""
    seg = SG.segment(work)
    report_stage(progress, 1)
    try:
        return seg, _polyarch_anchor(seg, n_boot)
    except AnalysisError as polyarch_error:
        dark, textured = dark_and_textured(work)
        if dark is None or textured is None or not thin_walled(dark, textured):
            raise
        seg = SG.segment(work, section=textured)
        found = _central_vessel_anchor(seg, dark, n_boot)
        if found is None:
            raise polyarch_error
        return seg, found


# ----------------------------------------------------------------------------- analysis

def cortical_lacunae(labels, masks, mx, damaged):
    """Aerenchyma lacunae of the cortex. Damaged parts are not judged: missing tissue there is
    not aerenchyma."""
    out = np.zeros(np.asarray(damaged).shape, bool)
    for z in ('inner_cortex_mask', 'outer_cortex_mask'):
        out |= CS.lacuna_mask(labels, np.asarray(masks[z], bool) & ~damaged, mx)
    return out


def _second_pass(labels, gray, section, masks, rho, bounds, walled_lacunae):
    """Faint cortex cells recovered, clusters split, small gaps filled, walled lacunae removed."""
    cortex = masks['inner_cortex_mask'] | masks['outer_cortex_mask']
    n_split = n_filled = n_walled = 0
    try:
        expected = RC.expected_area_profile(labels, rho, cortex)
        labels, recovered, n_recovered = RC.recover_faint_cells(labels, gray, cortex)
        labels, created, n_split, n_filled = RC.check_against_polar_profile(labels, recovered, rho, cortex, expected)
        recovered = recovered | created
        if walled_lacunae:
            labels, n_walled, _ = RC.remove_walled_lacunae(labels, gray, cortex, rho, expected, bounds['px_per_rho'],
                                                           background=float(np.median(gray[~section])))
        labels, _ = RC.drop_fragments(labels, rho, cortex, expected)
        recovered &= labels > 0
    except ValueError:   # no cortex cell to calibrate on: the first pass is kept
        recovered, n_recovered = np.zeros_like(section), 0
    return labels, recovered, {'recovered': n_recovered, 'split': n_split, 'filled': n_filled,
                               'walled_lacunae': n_walled if walled_lacunae else None}


def _figure(seg, labels, section, masks, mx, min_vessel, lacunae, losses, ell, bounds, work_pixel_um):
    """Histological figure, endodermis estimate and lacuna statistics (aerenchyma and preparation losses)."""
    zones = {k: np.asarray(masks[m], bool) for k, m in RD.ZONE_KEYS.items()}
    ellipses, vessel_mask = RD.vessel_ellipses(mx, int(min_vessel))
    tissue, props = RD.assign_tissues(labels, zones, vessel_mask)
    rep = B.anchor_report(ell)
    endo_obs, endo_total, endo_length = RD.endodermis_count(props, tissue, rep['major_axis'], rep['minor_axis'],
                                                            bounds['endo_outer'])
    in_cortex = (zones['inner_cortex'] | zones['outer_cortex']) & (section if section.any() else True)
    shown, lost = in_cortex & lacunae, in_cortex & losses
    anchor = (rep['center_x'], rep['center_y'], rep['major_axis'], rep['minor_axis'], rep['tilt_angle_deg'])
    figure = RD.render(labels, section, zones, shown, ellipses, vessel_mask, tissue, props, anchor,
                       bounds['endo_outer'], work_pixel_um, losses=lost)
    count = lambda m: cv2.connectedComponents(m.astype(np.uint8))[0] - 1  # noqa: E731
    return {'figure': figure, 'figure_with_legend': RD.with_legend(figure, losses_shown=bool(lost.any())),
            'endodermis': (endo_obs, endo_total, round(endo_length, 2)),
            'lacunae_count': int(count(shown)), 'lacunae_area_px': int(shown.sum()),
            'losses_count': int(count(lost)), 'losses_area_px': int(lost.sum())}


def analyse_section(image, pixel_size_um=None, n_boot=B.N_BOOT, walled_lacunae=True, scale=None, progress=None):
    """Segment and measure one cross-section (BGR image at its original resolution).

    Returns the state of the analysis: working image and scale, segmentation, anchor ellipse,
    boundaries, zone masks, cell labels after the second pass, damaged regions, lacunae, figure.
    Lengths inside the state are in working pixels; `scale` converts them back.
    """
    report_stage(progress, 0)
    work, scale, photometry = prepare(image, scale)
    work_pixel_um = pixel_size_um / scale if pixel_size_um else None
    seg, found = _segment_and_anchor(work, n_boot, progress)
    section, mx, min_vessel, anchor, gray, bounds, masks, ell, prof = found
    rho = B.rho_field(section.shape, ell)
    report_stage(progress, 2)
    labels, recovered, counts = _second_pass(np.asarray(seg['labels']), gray, section, masks, rho, bounds,
                                             walled_lacunae)
    damage = D.damaged_regions(gray, section, rho, D.phi_field(section.shape, ell), bounds['px_per_rho'])
    lacunae = cortical_lacunae(labels, masks, mx, damage['torn'] | damage['blurred'])
    cortex = np.asarray(masks['inner_cortex_mask'], bool) | np.asarray(masks['outer_cortex_mask'], bool)
    lacunae, losses, lacuna_rows = LC.classify_lacunae(lacunae, gray, labels, rho, ell, bounds, cortex)
    fig = _figure(seg, labels, section, masks, mx, min_vessel, lacunae, losses, ell, bounds, work_pixel_um)
    try:
        cell_files = CF.cortical_cell_files(labels, section, ell, bounds['endo_outer'], bounds['rhizo_layer_px'])
    except ValueError:
        cell_files = None
    return {'seg': seg, 'image': seg['image'], 'gray': gray, 'section': section, 'mx': mx, 'bounds': bounds,
            'min_vessel_area': min_vessel, 'masks': masks, 'ell': ell, 'prof': prof, 'labels': labels,
            'recovered': recovered, 'second_pass': counts, 'cell_files': cell_files, 'fig': fig,
            'pixel_size_um': pixel_size_um, 'scale': scale, 'rho': rho, 'photometry': photometry,
            'damage': damage, 'anchor': anchor, 'lacunae': lacunae, 'preparation_losses': losses,
            'lacuna_classes': lacuna_rows}


def rhizodermis_by_outline(section, layer_px):
    """Cells of the outermost layer: outline length of the section over the layer thickness."""
    cnts, _ = cv2.findContours(np.asarray(section).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts or not layer_px:
        return 0
    outline = cv2.approxPolyDP(max(cnts, key=cv2.contourArea), 1.0, True)
    return int(round(cv2.arcLength(outline, True) / layer_px))


def census(st):
    """Observed, imputed and total cells of every zone.

    Torn or blurred parts of the section are completed from the healthy cells of the same layers;
    the zones then follow the expected section, tears included. The stele is counted by lumens,
    the endodermis by its perimeter.
    """
    damage = st['damage']
    damaged = damage['torn'] | damage['blurred']
    masks = (B.zone_masks(st['rho'], damage['expected_section'], st['bounds']) if damage['torn'].any()
             else st['masks'])
    phi = D.phi_field(damaged.shape, st['ell']) if damaged.any() else None
    basins = CS.lumen_basins(st['gray'], np.asarray(st['section'], bool) & ~(np.asarray(st['mx']) > 0))
    shapes = CS.basin_shapes(basins)
    out = {}
    for z, mname in zip(ZONES, ZONE_MASKS):
        if z == 'endo':
            obs, tot, _ = st['fig']['endodermis']
        elif z in STELE_ZONES:
            factor = partial(D.polar_completion, st['labels'], masks[mname], damaged, st['mx'], st['rho'], phi)
            obs, tot = D.completed_count(partial(CS.stele_census, shapes=shapes), basins, masks[mname], damaged,
                                         st['mx'], factor)
        else:
            factor = (partial(D.outline_completion, damage['expected_section'], damaged) if z == 'rhizodermis'
                      else partial(D.polar_completion, st['labels'], masks[mname], damaged, st['mx'], st['rho'], phi))
            obs, tot = D.completed_count(CS.zone_census, st['labels'], masks[mname], damaged, st['mx'], factor,
                                         keep_lacunae=z in CORTEX_ZONES)
            if z == 'rhizodermis' and obs < MIN_DENSITY_CELLS:
                # too few epidermal cells to measure a density: one layer of cells as wide as the
                # layer is thick, along the outline of the section
                tot = max(obs, rhizodermis_by_outline(damage['expected_section'], st['bounds']['rhizo_layer_px']))
        out[z] = {'observed': int(obs), 'imputed': max(int(tot) - int(obs), 0), 'total': int(tot)}
    return out


def cell_areas(labels, masks, mx):
    """Lumen area of every segmented cell, by the zone under its centroid (vessels excluded)."""
    n = int(labels.max())
    if n == 0:
        return {z: [] for z in ZONES}
    area = np.bincount(labels.ravel(), minlength=n + 1)
    ys, xs = np.indices(labels.shape)
    cy = np.bincount(labels.ravel(), ys.ravel(), minlength=n + 1) / np.maximum(area, 1)
    cx = np.bincount(labels.ravel(), xs.ravel(), minlength=n + 1) / np.maximum(area, 1)
    ids = np.nonzero(area[1:])[0] + 1
    r, c = np.round(cy[ids]).astype(int), np.round(cx[ids]).astype(int)
    keep = ~np.asarray(mx)[r, c]
    ids, r, c = ids[keep], r[keep], c[keep]
    return {z: area[ids[np.asarray(masks[m])[r, c]]].tolist() for z, m in zip(ZONES, ZONE_MASKS)}


def metaxylem_vessels(st):
    """Area and axes of every anchor vessel: inside the half-height lumen edge ('raw') and of the
    ellipse fitted to that edge ('reg')."""
    image = st['seg']['polarised']
    mx = st['mx']
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mx.astype(np.uint8))
    rows = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < st['min_vessel_area']:
            continue
        comp = lab == i
        edge = V.lumen_edge(image, comp)
        if edge is None:
            cnts, _ = cv2.findContours(comp.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            outline, raw = cnts[0], float(stats[i, cv2.CC_STAT_AREA])
        else:
            outline, raw = edge.reshape(-1, 1, 2), float(cv2.contourArea(edge.reshape(-1, 1, 2)))
        (_, _), (w, h), _ = cv2.fitEllipse(outline)
        rows.append({'raw': raw, 'reg': float(np.pi * w * h / 4), 'major': float(max(w, h)), 'minor': float(min(w, h))})
    return rows
