"""Metaxylem anchor: the ring of large vessels around the stele.

Candidate rings are found by geometric consensus. Every triplet of round blobs of similar size
proposes the circle through their centres. The blobs of similar size lying near that circle
join it, the circle is refitted, and the ring is grown greedily while its angular spacing
improves.

Each candidate ring is then scored on four criteria in [0, 1]:

  regularity   1 - CV of the angular gaps between members
  support      1 - 2 / n (three points always lie on a circle)
  contrast     1 - l / median member area, l being the median cell lumen of the section
  elongation   median minor/major axis ratio of the members

The score is their geometric mean, so a ring that fails one criterion loses. The ring with the
highest score over all searches is the anchor, unless it is ragged.

Ragged rings. A ring of lysigenous aerenchyma lacunae, regular and much larger than the vessels,
can win on all four criteria and crowd the vessels out of the largest candidates. A vessel lumen,
bounded by a lignified wall, is convex; a lacuna left by collapsed cortical cells is not. When the
median solidity (area / convex hull area) of the winning ring's members is below CONVEX_MIN, the
search is run again on the largest convex candidates only. Its best ring replaces the ragged one
when it lies where the vessels of a ring of lacunae must be: concentric with it (centres within
RADIUS_TOL of its radius) and inside it, at no less than INNER_RING_MIN of its radius (a compact
cluster of pith or cortex cells is smaller).

Enclosing rings. In the pith, a ring of round cells can outscore the metaxylem ring around it:
contrast saturates once lumens are a few times the ordinary lumen, while the vessels, often
elongated along the radius, lose on elongation. Size and shape are therefore weighed together
between the winner and the convex rings that contain it (inner circle inside the outer one): the
ring kept is the one with the largest median member area times the geometric mean of regularity,
support and elongation, among those scoring at least ENCLOSING_SCORE_MIN of the winner's score.
The enclosing ring must also be better centred on the section than the winner: the metaxylem ring
is concentric with the root outline, while rings mixing vessels with cortex cells of similar size
drift off-centre.
"""
import itertools
import math

import cv2
import numpy as np

TRIPLET = 3
REFINE_ITERATIONS = 4
MIN_RADIUS_PX = 2.0
GROWTH_SLACK = 2.0        # growth tries blobs within this many tolerances of the current ring
MISSING_GAP_RATIO = 1.5   # an angular gap this many times the typical one holds a missing vessel

CRITERIA = ('regularity', 'support', 'contrast', 'elongation')
SCORE_FLOOR = 1e-6        # a zero criterion vetoes the ring without breaking the logarithm
CIRC_MIN = 0.3            # blobs less round than this are not vessel candidates
SIZE_RATIO = 2.0          # members of a ring differ in area by at most this factor
RADIUS_TOL = 0.25         # ... and lie within this relative distance of the circle
MAX_BLOBS = 40            # largest candidates considered
CONVEX_MIN = 0.9          # median member solidity below which a ring is ragged (aerenchyma, not vessels)
INNER_RING_MIN = 0.3      # a vessel ring replacing a ragged ring is at least this fraction of its radius
MIN_CONTOUR = 5           # points needed to fit an ellipse
ENCLOSING_SCORE_MIN = 0.9 # an enclosing ring replaces the winner only if it scores at least this fraction of it


def _circularity(component, area):
    cnts, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    perimeter = cv2.arcLength(max(cnts, key=len), True)
    return 4 * np.pi * area / max(perimeter ** 2, 1e-9)


def blob_table(binary):
    """Labels of the 4-connected blobs and, per blob, (label, area, circularity, centroid)."""
    n, lab, stats, cen = cv2.connectedComponentsWithStats(binary, connectivity=4)
    rows = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        crop = (lab[y:y + h, x:x + w] == i).astype(np.uint8)
        rows.append((i, float(area), _circularity(np.pad(crop, 1), area), cen[i]))
    return lab, rows


def circumcircle(p):
    """Centre and radius of the circle through three points (None when they are aligned)."""
    (x1, y1), (x2, y2), (x3, y3) = p
    d = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-9:
        return None
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    ux = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    uy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    return np.array([ux, uy]), float(np.hypot(x1 - ux, y1 - uy))


def fit_circle(pts):
    """Least-squares (Kasa) circle through points: centre, radius."""
    a = np.c_[2 * pts, np.ones(len(pts))]
    sol = np.linalg.lstsq(a, (pts ** 2).sum(1), rcond=None)[0]
    centre = sol[:2]
    return centre, float(np.sqrt(max(sol[2] + centre @ centre, 0.0)))


def angular_regularity(centroids, centre):
    """(1 - coefficient of variation of the angular gaps, number of members predicted missing)."""
    ang = np.sort(np.arctan2(centroids[:, 1] - centre[1], centroids[:, 0] - centre[0]))
    gaps = np.diff(np.r_[ang, ang[0] + 2 * np.pi])
    regularity = float(np.clip(1 - gaps.std() / gaps.mean(), 0, 1))
    typical = float(np.median(gaps))
    if typical <= 0:
        return regularity, 0
    wide = gaps[gaps >= MISSING_GAP_RATIO * typical]
    return regularity, int(np.round(wide / typical).sum() - len(wide))


def _ring_score(areas, centroids, centre):
    """Total area weighted by the angular regularity: large, evenly spaced rings win."""
    return float(areas.sum()) * angular_regularity(centroids, centre)[0]


class _Ring:
    """Membership rule of a ring: similar size and similar distance to the centre."""

    def __init__(self, areas, centroids):
        self.log_a = np.log(areas)
        self.pts = centroids

    def members(self, centre, radius, log_size, slack=1.0):
        dist = np.hypot(*(self.pts - centre).T)
        ok = ((np.abs(self.log_a - log_size) <= slack * np.log(SIZE_RATIO))
              & (np.abs(dist / radius - 1) <= slack * RADIUS_TOL))
        return np.flatnonzero(ok)

    def refine(self, idx):
        """Alternate circle fit and membership until stable: (members, centre, radius)."""
        centre = radius = None
        for _ in range(REFINE_ITERATIONS):
            if len(idx) < TRIPLET:
                return idx, centre, radius
            centre, radius = fit_circle(self.pts[idx])
            if radius < MIN_RADIUS_PX:
                return idx[:0], centre, radius
            new = self.members(centre, radius, float(np.median(self.log_a[idx])))
            if np.array_equal(new, idx):
                break
            idx = new
        return idx, centre, radius

    def _fit_if_consistent(self, idx):
        centre, radius = fit_circle(self.pts[idx])
        if radius < MIN_RADIUS_PX:
            return None
        ok = self.members(centre, radius, float(np.median(self.log_a[idx])))
        return (centre, radius) if np.isin(idx, ok).all() else None

    def extend(self, idx, centre, radius, areas):
        """Add, one at a time, the blob that most improves the ring score while the refitted
        ring still holds every member. This recovers a vessel of a slightly elliptical or
        off-centre ring that no circle through the others accepts."""
        score = _ring_score(areas[idx], self.pts[idx], centre)
        while True:
            best = None
            near = self.members(centre, radius, float(np.median(self.log_a[idx])), GROWTH_SLACK)
            for j in np.setdiff1d(near, idx):
                trial = np.sort(np.r_[idx, j])
                fit = self._fit_if_consistent(trial)
                if fit is None:
                    continue
                s = _ring_score(areas[trial], self.pts[trial], fit[0])
                if s > score and (best is None or s > best[0]):
                    best = (s, trial, fit)
            if best is None:
                return idx, centre, radius
            score, idx, (centre, radius) = best


def _consensus_rings(areas, centroids):
    """Every distinct ring of at least three members proposed by a triplet, refined and grown:
    [(member indices, centre, radius)]."""
    ring = _Ring(areas, centroids)
    seen, grown, rings = set(), set(), []
    for trip in itertools.combinations(range(len(areas)), TRIPLET):
        a = areas[list(trip)]
        if a.max() > SIZE_RATIO * a.min():
            continue
        circle = circumcircle(centroids[list(trip)])
        if circle is None or circle[1] < MIN_RADIUS_PX:
            continue
        start = ring.members(circle[0], circle[1], float(np.median(np.log(a))))
        key = start.tobytes()
        if len(start) < TRIPLET or key in seen:
            continue
        seen.add(key)
        idx, centre, radius = ring.refine(start)
        if len(idx) < TRIPLET or idx.tobytes() in grown:
            continue
        grown.add(idx.tobytes())
        idx, centre, radius = ring.extend(idx, centre, radius, areas)
        if len(idx) >= TRIPLET:
            rings.append((idx, centre, radius))
    return rings


def _elongation(component):
    """Minor/major axis of the ellipse fitted to one blob (uint8 0/1); 1 for a round blob."""
    cnts, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=len)
    if len(c) < MIN_CONTOUR:
        return 0.0
    _, (a1, a2), _ = cv2.fitEllipse(c)
    return min(a1, a2) / max(a1, a2, 1e-9)


def _solidity(component):
    """Area / convex hull area of one blob (uint8 0/1); 1 for a convex blob."""
    cnts, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cnts, key=len)
    hull = cv2.contourArea(cv2.convexHull(c))
    return float(np.clip(cv2.contourArea(c) / hull, 0, 1)) if hull > 0 else 0.0


def _crop(lab, i):
    ys, xs = np.nonzero(lab == i)
    return (lab[ys.min():ys.max() + 1, xs.min():xs.max() + 1] == i).astype(np.uint8)


def _blobs(mask, floor, convex=False, limit=MAX_BLOBS):
    """The `limit` largest round blobs of at least `floor` px (all of them when `limit` is None);
    with `convex`, the largest of those whose solidity is at least CONVEX_MIN."""
    binary = (np.asarray(mask) > 0).astype(np.uint8)
    lab, rows = blob_table(binary)
    rows = sorted((r for r in rows if r[1] >= floor and r[2] >= CIRC_MIN), key=lambda r: -r[1])
    kept, solidity = [], []
    for r in rows:
        if limit is not None and len(kept) == limit:
            break
        sol = _solidity(np.pad(_crop(lab, r[0]), 1))
        if not convex or sol >= CONVEX_MIN:
            kept.append(r)
            solidity.append(sol)
    ids = np.array([r[0] for r in kept], int)
    return {'labels': lab, 'ids': ids, 'areas': np.array([r[1] for r in kept], float),
            'centroids': np.array([r[3] for r in kept], float).reshape(-1, 2),
            'elongation': np.array([_elongation(np.pad(_crop(lab, i), 1)) for i in ids], float),
            'convexity': np.array(solidity, float), 'convex': convex}


def candidate_rings(blobs):
    """Every distinct ring with all the blobs its circle accepts: [{'members', 'centre', 'radius'}]."""
    areas, cents = blobs['areas'], blobs['centroids']
    if len(areas) < TRIPLET:
        return []
    rule = _Ring(areas, cents)
    seen, rings = set(), []
    for idx, centre, radius in _consensus_rings(areas, cents):
        idx = np.union1d(idx, rule.members(centre, radius, float(np.median(np.log(areas[idx])))))
        key = idx.tobytes()
        if key in seen:
            continue
        seen.add(key)
        centre, radius = fit_circle(cents[idx])
        rings.append({'members': idx, 'centre': np.asarray(centre, float), 'radius': float(radius)})
    return rings


def _vote(crit):
    return math.exp(sum(math.log(max(crit[k], SCORE_FLOOR)) for k in CRITERIA) / len(CRITERIA))


def criteria(blobs, members, centre, lumen_area):
    """The four criteria of one ring, their geometric mean ('score') and the median solidity of
    its members ('convexity', not part of the score)."""
    regularity, _ = angular_regularity(blobs['centroids'][members], centre)
    crit = {'regularity': float(regularity),
            'support': 1 - 2 / len(members),
            'contrast': max(0.0, 1 - lumen_area / float(np.median(blobs['areas'][members]))),
            'elongation': float(np.median(blobs['elongation'][members]))}
    crit['score'] = _vote(crit)
    crit['convexity'] = float(np.median(blobs['convexity'][members]))
    return crit


def _scored_rings(candidate_masks, lumen_area, floor, convex):
    """Every candidate ring of every search with its criteria: [(criteria, search, ring, blobs)]."""
    scored = []
    for search, mask in candidate_masks.items():
        if mask is None:
            continue
        blobs = _blobs(mask, floor, convex)
        for ring in candidate_rings(blobs):
            scored.append((criteria(blobs, ring['members'], ring['centre'], lumen_area), search, ring, blobs))
    return scored


def _best_ring(scored):
    best = None
    for item in scored:
        if best is None or item[0]['score'] > best[0]['score']:
            best = item
    return best


def _median_area(item):
    _, _, ring, blobs = item
    return float(np.median(blobs['areas'][ring['members']]))


def _contains(outer, inner):
    """Whether the circle of ring `outer` contains the circle of ring `inner`."""
    offset = float(np.hypot(*(np.asarray(outer['centre']) - inner['centre'])))
    return outer['radius'] > inner['radius'] and offset + inner['radius'] <= outer['radius']


def _size_and_shape(item):
    """Median member area times the geometric mean of regularity, support and elongation."""
    crit = item[0]
    shape = (max(crit['regularity'], SCORE_FLOOR) * max(crit['support'], SCORE_FLOOR)
             * max(crit['elongation'], SCORE_FLOOR)) ** (1 / 3)
    return _median_area(item) * shape


def _section_centre(section):
    """Centroid (x, y) of the section mask, or None when no section is given or it is empty."""
    if section is None:
        return None
    ys, xs = np.nonzero(np.asarray(section))
    return None if xs.size == 0 else np.array([xs.mean(), ys.mean()])


def _enclosing_ring(best, scored, centre=None):
    """The convex ring containing the winner that beats it, and every other such ring, on size and
    shape together (see _size_and_shape), or None. With a section centre, only rings centred closer
    to it than the winner are considered."""
    floor = ENCLOSING_SCORE_MIN * best[0]['score']
    offset = (lambda ring: float(np.hypot(*(np.asarray(ring['centre']) - centre)))) if centre is not None else None
    found, value = None, _size_and_shape(best)
    for item in scored:
        crit, _, ring, _ = item
        if crit['convexity'] < CONVEX_MIN or crit['score'] < floor or not _contains(ring, best[2]):
            continue
        if offset is not None and offset(ring) >= offset(best[2]):
            continue
        v = _size_and_shape(item)
        if v > value:
            found, value = item, v
    return found


def _inside(ring, ragged):
    """Whether `ring` is concentric with the ragged ring and inside it, but not a compact cluster."""
    offset = float(np.hypot(*(np.asarray(ring['centre']) - ragged['centre'])))
    return (offset <= RADIUS_TOL * ragged['radius']
            and INNER_RING_MIN * ragged['radius'] <= ring['radius'] < ragged['radius'])


def _complete_ring(ring, blobs, mask, floor):
    """Label ids of the ring members plus every other blob of the search the ring's own rule
    accepts (similar size, near the circle), MAX_BLOBS no longer applying: large cortex cells
    can push the smallest vessels out of the MAX_BLOBS largest candidates."""
    ids = blobs['ids'][ring['members']]
    every = _blobs(mask, floor, blobs['convex'], limit=None)
    if len(every['areas']) == 0:
        return ids
    rule = _Ring(every['areas'], every['centroids'])
    log_size = float(np.median(np.log(blobs['areas'][ring['members']])))
    return np.union1d(ids, every['ids'][rule.members(ring['centre'], ring['radius'], log_size)])


def best_anchor(candidate_masks, lumen_area, floor, section=None):
    """The best-scoring ring over all searches, or None.

    `candidate_masks` maps a search name to its vessel-candidate mask. A ragged winner (median
    member solidity below CONVEX_MIN: aerenchyma lacunae) is replaced by the best ring among the
    convex candidates when that ring is concentric with it and inside it (see _inside). The winner
    then gives way to an enclosing ring whose size and elongation together beat it and, when the
    `section` mask is given, that is better centred on it (see _enclosing_ring). The winner is
    then completed with the blobs its rule accepts beyond the MAX_BLOBS largest (see
    _complete_ring). Returns {'search', 'mask', 'count', 'centre', 'radius', 'criteria'};
    criteria['ragged_ring_replaced'], criteria['enclosing_ring_preferred'] tell which applied and
    criteria['completed_members'] how many vessels the completion added.
    """
    scored = _scored_rings(candidate_masks, lumen_area, floor, convex=False)
    best = _best_ring(scored)
    replaced = enclosed = False
    if best is None:
        return None
    convex_scored = _scored_rings(candidate_masks, lumen_area, floor, convex=True)
    if best[0]['convexity'] < CONVEX_MIN:
        convex = _best_ring(convex_scored)
        if convex is not None and _inside(convex[2], best[2]):
            best, replaced = convex, True
    outer = _enclosing_ring(best, scored + convex_scored, _section_centre(section))
    if outer is not None:
        best, enclosed = outer, True
    crit, search, ring, blobs = best
    ids = _complete_ring(ring, blobs, candidate_masks[search], floor)
    crit = {**crit, 'ragged_ring_replaced': replaced, 'enclosing_ring_preferred': enclosed,
            'completed_members': int(len(ids) - len(ring['members']))}
    lab = blobs['labels']
    keep = np.zeros(lab.max() + 1, bool)
    keep[ids] = True
    return {'search': search, 'mask': keep[lab], 'count': int(len(ids)),
            'centre': ring['centre'], 'radius': ring['radius'], 'criteria': crit}
