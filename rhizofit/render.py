"""Histological rendering of an analysed section: cells coloured by tissue, walls drawn as lines.

Each segmented cell is assigned to a tissue by the zone that holds its centroid. The figure
shows the zones as a pale underlay, the cells in the colour of their tissue, cortical lacunae
hatched, cell walls with tissue-specific widths, the endodermis as a continuous ring, and each
metaxylem vessel as its fitted ellipse.
"""
import cv2
import numpy as np
from skimage import measure

PT_TO_PX = 1.33               # line widths are given in points
ZONE_OPACITY = 0.32
CELL_OPACITY = 0.9
SCALE_BAR_UM = 200
LEGEND_WIDTH = 390
ENDO_LENGTH_RANGE = (10.0, 25.0)   # plausible endodermal cell length at working scale (px)
ENDO_LENGTH_DEFAULT = 16.0         # used when fewer than three endodermal cells are segmented

# Tissue styles (BGR colours): cell fill, zone underlay, wall colour, wall width (pt), drawing order.
TISSUES = {
    'rhizodermis': {'fill': (245, 220, 197), 'underlay': (250, 238, 225), 'wall': (56, 28, 10), 'pt': 0.75,
                    'order': 7, 'label': 'Rhizodermis'},
    'outer_cortex': {'fill': (182, 214, 252), 'underlay': (218, 235, 254), 'wall': (40, 75, 163), 'pt': 0.75,
                     'order': 6, 'label': 'Outer cortex'},
    'inner_cortex': {'fill': (209, 232, 196), 'underlay': (232, 245, 225), 'wall': (43, 77, 30), 'pt': 0.75,
                     'order': 5, 'label': 'Inner cortex'},
    'endodermis': {'fill': (168, 105, 158), 'underlay': (212, 180, 207), 'wall': (56, 13, 42), 'pt': 0.60,
                   'order': 4, 'label': 'Endodermis'},
    'vascular': {'fill': (138, 220, 246), 'underlay': (197, 238, 251), 'wall': (33, 58, 92), 'pt': 0.40,
                 'order': 3, 'label': 'Vascular cylinder'},
    'metaxylem': {'fill': (232, 243, 223), 'underlay': (244, 250, 240), 'wall': (30, 59, 14), 'pt': 1.20,
                  'order': 1, 'label': 'Metaxylem'},
    'pith': {'fill': (255, 215, 231), 'underlay': (255, 235, 243), 'wall': (75, 21, 74), 'pt': 0.50,
             'order': 2, 'label': 'Pith'},
}
SECTION_OUTLINE_PT = 1.5
ENDO_RING_PT = 1.2
LACUNA_PT = 0.35
LACUNA_COLOUR = (51, 51, 51)
LOSS_COLOUR = (150, 150, 155)
ZONE_KEYS = {'pith': 'pith_mask', 'vascular': 'vascular_mask', 'endodermis': 'endodermis_mask',
             'inner_cortex': 'inner_cortex_mask', 'outer_cortex': 'outer_cortex_mask',
             'rhizodermis': 'rhizodermis_mask'}
PRIORITY = ('endodermis', 'rhizodermis', 'pith', 'inner_cortex', 'outer_cortex', 'vascular')


def vessel_ellipses(mx, min_area):
    """Ellipse fitted to each metaxylem vessel of at least `min_area` px, and their filled mask."""
    h, w = mx.shape
    filled = np.zeros((h, w), bool)
    ellipses = []
    cnts, _ = cv2.findContours(np.asarray(mx).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for cnt in cnts:
        if cv2.contourArea(cnt) >= min_area and len(cnt) >= 5:
            ell = cv2.fitEllipse(cnt)
            ellipses.append(ell)
            m = np.zeros((h, w), np.uint8)
            cv2.ellipse(m, ell, 255, -1)
            filled |= m > 0
    return ellipses, filled


def assign_tissues(labels, zones, vessel_mask):
    """Tissue of every cell: metaxylem when its centroid lies in a vessel ellipse, else the zone
    holding its centroid (or, failing that, the zone it overlaps most). Returns ({label: tissue},
    regionprops)."""
    h, w = labels.shape
    props = measure.regionprops(labels)
    tissue = {}
    for p in props:
        cy = min(h - 1, max(0, int(round(p.centroid[0]))))
        cx = min(w - 1, max(0, int(round(p.centroid[1]))))
        if vessel_mask[cy, cx]:
            tissue[p.label] = 'metaxylem'
            continue
        found = next((k for k in PRIORITY if zones[k][cy, cx]), None)
        if found is None:
            cell = labels == p.label
            best = 0
            for k in PRIORITY:
                overlap = np.count_nonzero(cell & zones[k])
                if overlap > best:
                    best, found = overlap, k
        tissue[p.label] = found or 'inner_cortex'
    return tissue, props


def ellipse_perimeter(a, b):
    """Ramanujan's second approximation of the perimeter of an ellipse of semi-axes a, b."""
    h = ((a - b) ** 2) / ((a + b) ** 2 + 1e-6)
    return np.pi * (a + b) * (1.0 + (3.0 * h) / (10.0 + np.sqrt(4.0 - 3.0 * h + 1e-6)))


def endodermis_count(props, tissue, major, minor, endo_outer):
    """(observed cells, estimated cells, median cell length in px).

    The endodermis is a single layer of cells: its count is the perimeter of its outer boundary
    (an ellipse of semi-axes `endo_outer` times those of the anchor) divided by the median length
    of the endodermal cells that were segmented.
    """
    cells = [p for p in props if tissue[p.label] == 'endodermis']
    if len(cells) >= 3:
        length = float(np.median([max(p.axis_major_length, p.axis_minor_length) for p in cells]))
    else:
        length = ENDO_LENGTH_DEFAULT
    length = float(np.clip(length, *ENDO_LENGTH_RANGE))
    perimeter = ellipse_perimeter(major * endo_outer, minor * endo_outer)
    return len(cells), int(round(perimeter / max(1.0, length))), length


def _blend(canvas, mask, colour, alpha):
    canvas[mask] = ((1.0 - alpha) * canvas[mask] + alpha * np.array(colour, dtype=np.float32)).astype(np.uint8)


def _hatch_lacunae(canvas, lacunae, colour=LACUNA_COLOUR, rising=True):
    h, w = lacunae.shape
    canvas[lacunae] = (255, 255, 255)
    yy, xx = np.indices((h, w))
    canvas[(((xx + yy) if rising else (xx - yy)) % 7 == 0) & lacunae] = colour
    cnts, _ = cv2.findContours(lacunae.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if cnts:
        cv2.drawContours(canvas, cnts, -1, colour, max(1, int(round(LACUNA_PT * PT_TO_PX))), cv2.LINE_AA)


def _width_2x(pt, minimum=1):
    return max(minimum, int(round(pt * PT_TO_PX * 2.0)))


def _draw_walls(labels, props, tissue, section, anchor, endo_outer, vessel_mask):
    """Cell walls, section outline and endodermal ring drawn at twice the resolution:
    (colour image, coverage), both at 2x."""
    h, w = labels.shape
    colour = np.zeros((h * 2, w * 2, 3), np.uint8)
    alpha = np.zeros((h * 2, w * 2), np.float32)

    def paint(mask, wall_colour):
        idx = mask > 0
        colour[idx] = wall_colour
        alpha[idx] = np.maximum(alpha[idx], mask[idx] / 255.0)

    contours = {k: [] for k in TISSUES if k != 'metaxylem'}
    for p in props:
        if tissue[p.label] == 'metaxylem':
            continue
        r0, c0, r1, c1 = p.bbox
        r0, c0, r1, c1 = max(0, r0 - 1), max(0, c0 - 1), min(h, r1 + 1), min(w, c1 + 1)
        cnts, _ = cv2.findContours((labels[r0:r1, c0:c1] == p.label).astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_NONE)
        for cnt in cnts:
            c2 = cnt.copy()
            c2[:, :, 0] = (c2[:, :, 0] + c0) * 2
            c2[:, :, 1] = (c2[:, :, 1] + r0) * 2
            contours[tissue[p.label]].append(c2)
    for key in sorted(contours, key=lambda k: TISSUES[k]['pt']):   # thicker walls drawn last
        if contours[key]:
            m = np.zeros((h * 2, w * 2), np.uint8)
            cv2.drawContours(m, contours[key], -1, 255, _width_2x(TISSUES[key]['pt']), cv2.LINE_AA)
            paint(m, TISSUES[key]['wall'])

    if section.any():
        sec2 = cv2.resize(section.astype(np.uint8), (w * 2, h * 2), interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(sec2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if cnts:
            m = np.zeros((h * 2, w * 2), np.uint8)
            cv2.drawContours(m, cnts, -1, 255, _width_2x(SECTION_OUTLINE_PT, 2), cv2.LINE_AA)
            paint(m, TISSUES['rhizodermis']['wall'])

    cx, cy, major, minor, tilt = anchor
    box = ((cx * 2.0, cy * 2.0), (major * endo_outer * 4.0, minor * endo_outer * 4.0), tilt)
    m = np.zeros((h * 2, w * 2), np.uint8)
    cv2.ellipse(m, box, 255, _width_2x(ENDO_RING_PT, 2), cv2.LINE_AA)
    m[cv2.resize(vessel_mask.astype(np.uint8), (w * 2, h * 2), interpolation=cv2.INTER_NEAREST) > 0] = 0
    paint(m, TISSUES['endodermis']['wall'])
    return colour, alpha


def render(labels, section, zones, lacunae, ellipses, vessel_mask, tissue, props, anchor, endo_outer,
           pixel_size_um=None, losses=None):
    """The histological figure (BGR) at the size of the label map.

    `zones` maps tissue names to zone masks, `anchor` is (cx, cy, major semi-axis, minor
    semi-axis, tilt in degrees). A scale bar is drawn when the pixel size is known.
    """
    h, w = labels.shape
    roi = section if section.any() else np.ones((h, w), bool)
    canvas = np.full((h, w, 3), 253, np.uint8)
    layers = {**zones, 'metaxylem': vessel_mask}
    for key, style in sorted(TISSUES.items(), key=lambda kv: kv[1]['order']):
        mask = layers[key] & roi
        if mask.any():
            _blend(canvas, mask, style['underlay'], ZONE_OPACITY)
    for p in props:
        _blend(canvas, labels == p.label, TISSUES[tissue[p.label]]['fill'], CELL_OPACITY)
    if lacunae.any():
        _hatch_lacunae(canvas, lacunae)
    if losses is not None and losses.any():
        _hatch_lacunae(canvas, losses, LOSS_COLOUR, rising=False)

    colour2, alpha2 = _draw_walls(labels, props, tissue, section, anchor, endo_outer, vessel_mask)
    colour1 = cv2.resize(colour2, (w, h), interpolation=cv2.INTER_AREA)
    alpha1 = cv2.resize(alpha2, (w, h), interpolation=cv2.INTER_AREA)
    a3 = np.dstack([alpha1, alpha1, alpha1])
    figure = ((1.0 - a3) * canvas + a3 * colour1).astype(np.uint8)

    mx_style = TISSUES['metaxylem']
    for ell in ellipses:
        cv2.ellipse(figure, ell, tuple(map(int, np.array(mx_style['fill'], np.uint8))), -1)
        cv2.ellipse(figure, ell, mx_style['wall'], max(2, int(round(mx_style['pt'] * PT_TO_PX))), cv2.LINE_AA)
    if pixel_size_um:
        bar = int(round(SCALE_BAR_UM / pixel_size_um))
        x1, y = w - bar - 40, h - 35
        cv2.line(figure, (x1, y), (w - 40, y), (20, 20, 30), 4, cv2.LINE_AA)
        cv2.putText(figure, f'{SCALE_BAR_UM} um', (x1 + 10, y - 10), cv2.FONT_HERSHEY_DUPLEX, 0.46, (20, 20, 30),
                    1, cv2.LINE_AA)
    return figure


def with_legend(figure, lacunae_shown=True, losses_shown=False):
    """The figure with a colour key on its right."""
    h, w = figure.shape[:2]
    out = np.full((h, w + LEGEND_WIDTH, 3), 255, np.uint8)
    out[:, :w] = figure
    cv2.line(out, (w, 0), (w, h), (220, 220, 225), 1, cv2.LINE_AA)
    y = 40
    cv2.putText(out, 'Tissues', (w + 20, y), cv2.FONT_HERSHEY_DUPLEX, 0.6, (20, 20, 30), 1, cv2.LINE_AA)
    y += 30
    keys = ('rhizodermis', 'outer_cortex', 'inner_cortex', 'endodermis', 'vascular', 'metaxylem', 'pith')
    items = [(TISSUES[k]['label'], TISSUES[k]['fill'], TISSUES[k]['wall'], False) for k in keys]
    if lacunae_shown:
        items.insert(3, ('Lacunae (aerenchyma)', (255, 255, 255), LACUNA_COLOUR, 'rising'))
    if losses_shown:
        items.insert(4, ('Preparation losses', (255, 255, 255), LOSS_COLOUR, 'falling'))
    for name, fill, wall, hatched in items:
        cv2.rectangle(out, (w + 20, y - 12), (w + 55, y + 8), fill, -1)
        if hatched == 'rising':
            cv2.line(out, (w + 22, y + 6), (w + 53, y - 10), LACUNA_COLOUR, 1, cv2.LINE_AA)
        elif hatched == 'falling':
            cv2.line(out, (w + 22, y - 10), (w + 53, y + 6), LOSS_COLOUR, 1, cv2.LINE_AA)
        cv2.rectangle(out, (w + 20, y - 12), (w + 55, y + 8), wall, 1, cv2.LINE_AA)
        cv2.putText(out, name, (w + 64, y + 2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (30, 30, 40), 1, cv2.LINE_AA)
        y += 28
    return out
