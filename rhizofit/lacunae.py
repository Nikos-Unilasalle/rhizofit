"""Cortical lacunae: lysigenous aerenchyma or preparation loss.

Lysigenous aerenchyma forms several radial channels in the mid cortex. The channels are separated
by radial bridges of living cells, spare the innermost cortical layer and stay enclosed by the outer
cortex. A lacuna that breaks these rules is reported as a probable preparation loss instead:

- open: the slide around the section reaches it through empty pixels (an open tear, or an outer
  cortex shredded by the blade);
- detached: it is large, runs along the layers and reaches the endodermis (the cortex has come
  away from the stele);
- isolated: its section holds fewer than MIN_CHANNELS lacunae, and it reaches the endodermis or
  runs along the layers (a collapsed or torn patch rather than a set of channels).

Sizes are in expected cells (median area of the segmented cortex cells), so the rules do not
depend on the image resolution. Orientation compares the radial and tangential extents of the
lacuna around the anchor centre.
"""
import cv2
import numpy as np

MIN_CHANNELS = 3            # aerenchyma forms at least this many channels of MIN_CHANNEL_CELLS cells
MIN_CHANNEL_CELLS = 5
ENDO_GAP_CELLS = 0.5        # closer than this to the endodermis: the lacuna reaches it
TANGENTIAL_RATIO = 0.6      # radial / tangential extent below this: the lacuna runs along the layers
DETACHED_RATIO = 0.5
DETACHED_CELLS = 20
OPEN_SHARE = 0.1            # share of the lacuna reached from the slide outside the section
EMPTY_LEVEL = 0.75          # empty pixel: this far from the lumen level towards the slide level
EMPTY_SMOOTHING = 1.5       # Gaussian sigma (px) before the emptiness test


def _expected_cell_px(labels, cortex):
    _, counts = np.unique(labels[cortex & (labels > 0)], return_counts=True)
    return float(np.median(counts)) if len(counts) else np.nan


def _reached_from_slide(gray, labels, cortex):
    """Empty pixels connected to the image border: the slide and what opens onto it."""
    g = cv2.GaussianBlur(gray, (0, 0), EMPTY_SMOOTHING).astype(np.float32)
    slide = float(np.median(np.concatenate([g[0], g[-1], g[:, 0], g[:, -1]])))
    lumen = float(np.median(g[cortex & (labels > 0)]))
    empty = (g >= lumen + EMPTY_LEVEL * (slide - lumen)).astype(np.uint8)
    _, lab = cv2.connectedComponents(empty, connectivity=8)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    return np.isin(lab, border[border > 0])


def _describe(mask, rho, phi, endo_outer, cell_px, cell_rho, reached):
    r, p = rho[mask], phi[mask]
    mean = np.angle(np.exp(1j * p).mean())
    dp = np.angle(np.exp(1j * (p - mean)))
    radial = np.percentile(r, 95) - np.percentile(r, 5)
    tangential = (np.percentile(dp, 95) - np.percentile(dp, 5)) * float(np.median(r))
    return {'cells': float(mask.sum() / cell_px),
            'endo_gap_cells': float((np.percentile(r, 2) - endo_outer) / cell_rho),
            'radial_ratio': float(radial / max(tangential, 1e-6)),
            'open_share': float(reached[mask].mean())}


def _kind(d, n_channels):
    reaches_endo = d['endo_gap_cells'] < ENDO_GAP_CELLS
    if d['open_share'] > OPEN_SHARE:
        return 'open'
    if reaches_endo and d['radial_ratio'] < DETACHED_RATIO and d['cells'] >= DETACHED_CELLS:
        return 'detached'
    if n_channels < MIN_CHANNELS and (reaches_endo or d['radial_ratio'] < TANGENTIAL_RATIO):
        return 'isolated'
    return 'aerenchyma'


def classify_lacunae(lacunae, gray, labels, rho, ell, bounds, cortex):
    """Split the cortical lacunae into aerenchyma and probable preparation losses.

    Returns (aerenchyma mask, loss mask, one dict per lacuna with its descriptors and kind).
    """
    lacunae = np.asarray(lacunae, bool)
    empty = np.zeros_like(lacunae)
    if not lacunae.any():
        return lacunae.copy(), empty, []
    cell_px = _expected_cell_px(labels, cortex)
    if not np.isfinite(cell_px):
        return lacunae.copy(), empty, []
    cell_rho = np.sqrt(cell_px) / bounds['px_per_rho']
    yy, xx = np.indices(lacunae.shape)
    phi = np.arctan2(yy - ell[1], xx - ell[0])
    reached = _reached_from_slide(gray, labels, cortex)
    n, lab = cv2.connectedComponents(lacunae.astype(np.uint8), connectivity=8)
    rows = [_describe(lab == i, rho, phi, bounds['endo_outer'], cell_px, cell_rho, reached) for i in range(1, n)]
    n_channels = sum(d['cells'] >= MIN_CHANNEL_CELLS for d in rows)
    for d in rows:
        d['kind'] = _kind(d, n_channels)
    keep = [i + 1 for i, d in enumerate(rows) if d['kind'] == 'aerenchyma']
    aerenchyma = np.isin(lab, keep) & lacunae
    return aerenchyma, lacunae & ~aerenchyma, rows
