"""First localisation of the stele, before the metaxylem anchor is known.

Cell sizes are read along a relative radius (0 at the centre of the section, 1 on its outline)
and split into zones of homogeneous size. The small cells at the centre form the core (the stele);
cells much larger than their neighbours along the radius are flagged as vessel candidates. The
stele outline is then traced as the closed path of strongest darkening around that core.
"""
import cv2
import numpy as np

N_ANGLES = 720
TORN_DEPTH = 0.12        # a ray this much shorter than the convex hull's crosses a tear
ENVELOPE_PASSES = 3      # restore the outline, re-centre, repeat


def centroid(mask):
    mo = cv2.moments(mask, True)
    if mo['m00'] == 0:
        return None
    return mo['m10'] / mo['m00'], mo['m01'] / mo['m00']


def _filled(points, shape):
    out = np.zeros(shape, np.uint8)
    cv2.fillPoly(out, [np.round(points).astype(np.int32)], 1)
    return out


def boundary_radius(mask, cx, cy, smooth=0.0, ignore_border=False, n_angles=N_ANGLES):
    """Distance from (cx, cy) to the outermost outline point, in `n_angles` directions.

    With `ignore_border`, outline points on the image frame are dropped and interpolated over,
    so an object cut by the frame keeps a round outline. `smooth` is a moving average in degrees.
    """
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    pts = max(cnts, key=cv2.contourArea)[:, 0, :].astype(np.float64)
    if ignore_border:
        h, w = mask.shape
        inner = (pts[:, 0] > 1) & (pts[:, 0] < w - 2) & (pts[:, 1] > 1) & (pts[:, 1] < h - 2)
        if inner.sum() >= 8:
            pts = pts[inner]
    ang = np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx)
    rad = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
    bins = ((ang + np.pi) / (2 * np.pi) * n_angles).astype(int) % n_angles
    rb = np.zeros(n_angles)
    np.maximum.at(rb, bins, rad)
    empty = rb == 0
    if empty.all():
        return None
    if empty.any():
        rb[empty] = np.interp(np.where(empty)[0], np.where(~empty)[0], rb[~empty], period=n_angles)
    k = max(1, int(round(smooth / 360 * n_angles))) | 1
    if k > 1:
        rb = np.convolve(np.r_[rb[-(k // 2):], rb, rb[:k // 2]], np.ones(k) / k, 'valid')
    return rb


def intact_envelope(mask):
    """The outline the section would have without bites or torn sectors, filled.

    Rays much shorter than those of the convex hull cross damage; their length is interpolated
    from the intact rays on both sides, so a torn sector is closed by an arc rather than by a
    chord. The centre then moves to the centroid of the restored outline and the step repeats.
    """
    mask = (np.asarray(mask) > 0).astype(np.uint8)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return mask
    hull = _filled(cv2.convexHull(max(cnts, key=cv2.contourArea))[:, 0, :], mask.shape)
    restored = hull
    th = (np.arange(N_ANGLES) + 0.5) / N_ANGLES * 2 * np.pi - np.pi
    for _ in range(ENVELOPE_PASSES):
        c = centroid(restored)
        if c is None:
            return hull
        r_obj = boundary_radius(mask, c[0], c[1])
        r_hull = boundary_radius(hull, c[0], c[1])
        if r_obj is None or r_hull is None:
            return hull
        torn = r_obj < (1 - TORN_DEPTH) * r_hull
        if torn.all():
            return hull
        r = r_obj.copy()
        if torn.any():
            r[torn] = np.interp(np.flatnonzero(torn), np.flatnonzero(~torn), r_obj[~torn], period=N_ANGLES)
        restored = _filled(np.c_[c[0] + np.cos(th) * r, c[1] + np.sin(th) * r], mask.shape) | mask
    return restored


def _angle_bin(theta):
    return ((theta + np.pi) / (2 * np.pi) * N_ANGLES).astype(int) % N_ANGLES


def radial_coordinates(section, cells, centre_mask=None, smooth=3.0):
    """Relative radius of every pixel and every cell of the section.

    The centre is the centroid of `centre_mask` when given, else that of the intact envelope of
    the section. Returns (position map: radius in [0, 1] inside the section and -1 outside,
    cells with 'rho' added), or (None, []) when the section is empty.
    """
    mask = (section > 0).astype(np.uint8)
    h, w = mask.shape
    reference = intact_envelope(mask)
    centre = centroid((centre_mask > 0).astype(np.uint8)) if centre_mask is not None else None
    centre = centre or centroid(reference)
    if centre is None:
        return None, []
    cx, cy = centre
    rb = boundary_radius(reference, cx, cy, smooth, ignore_border=True)
    if rb is None:
        return None, []
    yy, xx = np.mgrid[0:h, 0:w]
    rho = np.hypot(xx - cx, yy - cy) / np.maximum(rb[_angle_bin(np.arctan2(yy - cy, xx - cx))], 1e-6)
    position = np.where(mask > 0, np.minimum(rho, 1.0), -1.0).astype(np.float32)
    out = []
    for c in cells:
        t = np.arctan2(c['cy'] - cy, c['cx'] - cx)
        d = float(np.hypot(c['cx'] - cx, c['cy'] - cy))
        out.append({**c, 'rho': float(d / max(rb[_angle_bin(np.array(t))], 1e-6))})
    return position, out


# ----------------------------------------------------------------------------- size zoning

MAX_GROUPS = 300          # above this, consecutive cells are pooled before the exact segmentation
MAX_ZONES = 6
MIN_ITEMS = 12            # cells per zone, at least
OUTLIER_MAD = 3.0         # a cell this many robust SDs larger than its neighbours is an outlier
SIMILAR = 0.8             # neighbouring zones whose median sizes differ less are alike


def _pool(pos, val, wt):
    """Sufficient statistics (sum w, sum wv, sum wv^2, count, last position) of consecutive groups."""
    n = len(pos)
    edges = np.linspace(0, n, min(n, MAX_GROUPS) + 1).astype(int)
    sl = [slice(a, b) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    W = np.array([wt[s].sum() for s in sl])
    S1 = np.array([(wt[s] * val[s]).sum() for s in sl])
    S2 = np.array([(wt[s] * val[s] ** 2).sum() for s in sl])
    C = np.array([s.stop - s.start for s in sl])
    P = np.array([pos[s.stop - 1] for s in sl])
    return W, S1, S2, C, P


def _segment(W, S1, S2, C, k):
    """Optimal split of the ordered groups into k contiguous zones (weighted least squares,
    dynamic programming). Returns (cost, cut indices)."""
    n = len(W)
    cw, c1, c2, cc = (np.r_[0, np.cumsum(a)] for a in (W, S1, S2, C))
    cost = np.full((k + 1, n + 1), np.inf)
    back = np.zeros((k + 1, n + 1), int)
    cost[0, 0] = 0.0
    for m in range(1, k + 1):
        for j in range(1, n + 1):
            i = np.arange(0, j)
            i = i[(cc[j] - cc[i] >= MIN_ITEMS) & np.isfinite(cost[m - 1, i])]
            if not len(i):
                continue
            ww = np.maximum(cw[j] - cw[i], 1e-12)
            seg = (c2[j] - c2[i]) - (c1[j] - c1[i]) ** 2 / ww
            tot = cost[m - 1, i] + seg
            a = int(np.argmin(tot))
            cost[m, j], back[m, j] = tot[a], i[a]
    if not np.isfinite(cost[k, n]):
        return np.inf, []
    cuts, j = [], n
    for m in range(k, 0, -1):
        j = back[m, j]
        cuts.append(j)
    return float(cost[k, n]), sorted(cuts)[1:]


def _fit(pos, val, wt, k):
    """(cost, zone boundaries) of the best k-zone split, or None."""
    W, S1, S2, C, P = _pool(pos, val, wt)
    sse, cuts = _segment(W, S1, S2, C, k)
    if not np.isfinite(sse) or len(cuts) != k - 1:
        return None
    return sse, [float((P[c - 1] + P[c]) / 2) if c < len(P) else float(P[-1]) for c in cuts]


def _choose_zones(pos, val, wt):
    """Number of zones and their boundaries, by BIC (three parameters per zone)."""
    best = None
    for k in range(1, MAX_ZONES + 1):
        f = _fit(pos, val, wt, k)
        if f is None:
            break
        bic = len(pos) * np.log(max(f[0], 1e-12) / wt.sum()) + 3 * k * np.log(len(pos))
        if best is None or bic < best[0]:
            best = (bic, k, f[1])
    return best[1:] if best else None


def _larger_than_neighbours(val, window):
    """Cells larger than the running median of their neighbours along the radius by more than
    OUTLIER_MAD robust standard deviations (1.4826 MAD of the residuals)."""
    n = len(val)
    half = max(2, window // 2)
    local = np.array([np.median(val[max(0, i - half):i + half + 1]) for i in range(n)])
    res = val - local
    sd = max(1.4826 * np.median(np.abs(res - np.median(res))), 1e-6)
    return res > OUTLIER_MAD * sd


def _main_zone_start(k, edges, medians):
    """First zone of the main zone: the zone with the largest share of a disc, grown over
    neighbours of similar median size."""
    share = [max(edges[z + 1], 0) ** 2 - max(edges[z], 0) ** 2 for z in range(k)]
    m = int(np.argmax(share))
    first = m
    while first > 0 and abs(medians[first - 1] - medians[m]) <= -np.log(SIMILAR) + 1e-9:
        first -= 1
    return first


def _largest_rise(boundaries, medians):
    """Boundary with the largest step up of the median size beyond SIMILAR, or None."""
    best, best_step = None, 0.0
    lim = -np.log(SIMILAR)
    for z in boundaries:
        step = medians[z] - medians[z - 1]
        if step > lim + 1e-9 and step > best_step:
            best, best_step = z, step
    return best


def _core_end(k, edges, medians):
    """Index of the first zone outside the core: the largest rise of cell size up to the main
    zone (the whole profile when the innermost zone is the main one; past the main zone when
    nothing rises before it). 0 when cell size never rises."""
    first = _main_zone_start(k, edges, medians)
    best = _largest_rise(range(1, first + 1) if first > 0 else range(1, k), medians)
    if best is None and first > 0:
        best = _largest_rise(range(first + 1, k), medians)
    return best or 0


def size_zoning(cells, position):
    """Split cells by their size along the relative radius.

    Cell radii are compared on a log scale, weighted by the closure score of each cell. Cells much
    larger than their neighbours are set aside before the fit. Returns (core mask, outlier
    cells): the core holds the pixels inside the first rise of cell size, None when there is no
    such rise.
    """
    rows = []
    for c in cells:
        p, v, w = c.get('rho'), c.get('radius'), c.get('score')
        if p is None or v is None or not np.isfinite(p) or not np.isfinite(v) or v <= 0:
            continue
        rows.append((p, np.log(v), np.clip(w if w is not None and np.isfinite(w) else 1.0, 0.2, 5.0), c))
    if len(rows) < MIN_ITEMS:
        return None, []
    rows.sort(key=lambda r: r[0])
    pos = np.array([r[0] for r in rows])
    val = np.array([r[1] for r in rows])
    wt = np.array([r[2] for r in rows])
    outlier = _larger_than_neighbours(val, 2 * MIN_ITEMS + 1)
    found = _choose_zones(pos[~outlier], val[~outlier], wt[~outlier])
    if found is None:
        return None, []
    k, bounds = found
    zone_of = np.searchsorted(bounds, pos, side='right')
    medians = [float(np.median(val[(zone_of == z) & ~outlier])) for z in range(k)]
    edges = [float(pos.min())] + bounds + [float(pos.max())]
    outliers = [r[3] for r, o in zip(rows, outlier) if o]
    end = _core_end(k, edges, medians)
    if end == 0 or position is None:
        return None, outliers
    pm = position.astype(np.float32)
    inside = np.isfinite(pm) & (pm >= 0)
    return (inside & (pm < edges[end])).astype(np.uint8) * 255, outliers


# ----------------------------------------------------------------------------- stele outline

RING_ANGLES = 360
RING_STEPS = 200


def _closed_path(score, max_step):
    """Closed path through a polar score map (rows: angles, columns: radius steps) of largest
    total score, moving at most `max_step` columns between angles. Dynamic programming over three
    turns; the middle turn is closed and free of start effects."""
    n, m = score.shape
    s3 = np.vstack([score] * 3)
    acc = s3[0].copy()
    back = np.zeros((3 * n, m), np.int32)
    cols = np.arange(m)
    for t in range(1, 3 * n):
        best = np.full(m, -np.inf)
        arg = np.zeros(m, np.int32)
        for d in range(-max_step, max_step + 1):
            sh = np.roll(acc, d)
            if d > 0:
                sh[:d] = -np.inf
            elif d < 0:
                sh[d:] = -np.inf
            better = sh > best
            best[better] = sh[better]
            arg[better] = (cols - d)[better]
        acc = best + s3[t]
        back[t] = arg
    path = np.zeros(3 * n, np.int32)
    path[-1] = int(np.argmax(acc))
    for t in range(3 * n - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path[n:2 * n]


def stele_outline(gray, core, section, sigma=8.0, band=(0.5, 1.5), max_step=1, passes=6):
    """Mask of the stele: the closed contour where the image brightens most when going out from
    the core, searched between `band` times the core radius in every direction.

    The search re-centres on the region found and repeats until the centre moves less than a
    pixel. Returns None when there is no core.
    """
    if core is None:
        return None
    g = gray.astype(np.float32)
    h, w = g.shape
    region = (section > 0).astype(np.uint8)
    prior = (core > 0).astype(np.uint8) & region
    c = centroid(prior)
    if c is None:
        return None
    rf = region.astype(np.float32)   # average over the section only: the slide does not bleed in
    feat = cv2.GaussianBlur((255 - g) * rf, (0, 0), sigma) / np.maximum(cv2.GaussianBlur(rf, (0, 0), sigma), 1e-3)
    th = np.linspace(-np.pi, np.pi, RING_ANGLES, endpoint=False) + np.pi / RING_ANGLES
    frac = np.linspace(0, 1, RING_STEPS)
    cx, cy = c
    inside = prior
    for _ in range(passes):
        rp = boundary_radius(prior, cx, cy, ignore_border=True, n_angles=RING_ANGLES)
        rs = boundary_radius(region, cx, cy, ignore_border=True, n_angles=RING_ANGLES)
        if rp is None or rs is None:
            return None
        r_lo = band[0] * rp
        r_hi = np.maximum(np.minimum(band[1] * rp, 0.95 * rs), r_lo + 2)
        rad = r_lo[:, None] + (r_hi - r_lo)[:, None] * frac[None]
        xs = (cx + np.cos(th)[:, None] * rad).astype(np.float32)
        ys = (cy + np.sin(th)[:, None] * rad).astype(np.float32)
        polar = cv2.remap(feat, xs, ys, cv2.INTER_LINEAR)
        score = -np.gradient(polar, axis=1)
        score /= max(float(score.std()), 1e-6)
        path = _closed_path(score, max_step)
        r_path = rad[np.arange(RING_ANGLES), path]
        pts = np.stack([cx + np.cos(th) * r_path, cy + np.sin(th) * r_path], 1)
        inside = np.zeros((h, w), np.uint8)
        cv2.fillPoly(inside, [np.round(pts).astype(np.int32)], 1)
        inside &= region
        nc = centroid(inside)
        if nc is None:
            return None
        moved = np.hypot(nc[0] - cx, nc[1] - cy)
        cx, cy = nc
        prior = inside
        if moved < 1.0:
            break
    return inside * 255
