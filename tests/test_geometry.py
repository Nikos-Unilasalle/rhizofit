import numpy as np
import pytest

from rhizofit import anchor, boundaries, masks, render


def ring_mask(n_vessels=6, ring_radius=120, vessel_radius=18, size=400):
    yy, xx = np.indices((size, size))
    out = np.zeros((size, size), np.uint8)
    for k in range(n_vessels):
        t = 2 * np.pi * k / n_vessels
        cx, cy = size / 2 + ring_radius * np.cos(t), size / 2 + ring_radius * np.sin(t)
        out[np.hypot(xx - cx, yy - cy) <= vessel_radius] = 255
    return out


def test_circumcircle_of_three_points_on_a_circle():
    pts = np.array([[10.0, 0.0], [0.0, 10.0], [-10.0, 0.0]])
    centre, radius = anchor.circumcircle(pts)
    assert np.allclose(centre, [0, 0]) and radius == pytest.approx(10)


def test_circumcircle_of_aligned_points_is_none():
    assert anchor.circumcircle(np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0]])) is None


def test_fit_circle_recovers_centre_and_radius():
    t = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    centre, radius = anchor.fit_circle(np.c_[5 + 3 * np.cos(t), -2 + 3 * np.sin(t)])
    assert np.allclose(centre, [5, -2]) and radius == pytest.approx(3)


def test_regular_ring_has_full_regularity_and_no_missing_member():
    t = np.linspace(0, 2 * np.pi, 6, endpoint=False)
    regularity, missing = anchor.angular_regularity(np.c_[np.cos(t), np.sin(t)], (0, 0))
    assert regularity == pytest.approx(1) and missing == 0


def test_best_anchor_finds_every_vessel_of_a_ring():
    best = anchor.best_anchor({'stele': ring_mask()}, lumen_area=50, floor=100)
    assert best['count'] == 6
    assert np.allclose(best['centre'], [200, 200], atol=1)


def aerenchyma_mask(size=700, n_vessels=22, n_lacunae=20):
    """A ring of small round vessels inside a ring of large ragged lacunae, as in a root with
    lysigenous aerenchyma: the lacunae outnumber the free places among the largest candidates."""
    out = ring_mask(n_vessels, ring_radius=110, vessel_radius=11, size=size)
    yy, xx = np.indices((size, size))
    for k in range(n_lacunae):
        t = 2 * np.pi * k / n_lacunae
        cx, cy = size / 2 + 270 * np.cos(t), size / 2 + 270 * np.sin(t)
        r, a = np.hypot(xx - cx, yy - cy), np.arctan2(yy - cy, xx - cx)
        out[r <= 34 * (1 - 0.35 * (np.cos(5 * a) > 0.3))] = 255   # five deep notches
    return out


def test_ring_of_ragged_lacunae_gives_way_to_the_vessels():
    best = anchor.best_anchor({'whole': aerenchyma_mask()}, lumen_area=50, floor=100)
    assert best['criteria']['ragged_ring_replaced']
    assert best['count'] == 22
    assert best['radius'] == pytest.approx(110, rel=0.05)


def nested_rings_mask(size=700):
    """Eight small round pith cells, off-centre, inside a ring of twenty large vessels elongated
    along the radius: the round pith ring scores best, the vessel ring holds the larger lumens."""
    yy, xx = np.indices((size, size))
    out = np.zeros((size, size), np.uint8)
    for k in range(8):
        t = 2 * np.pi * k / 8
        cx, cy = size / 2 + 30 + 60 * np.cos(t), size / 2 + 60 * np.sin(t)
        out[np.hypot(xx - cx, yy - cy) <= 12] = 255
    for k in range(20):
        t = 2 * np.pi * k / 20
        cx, cy = size / 2 + 220 * np.cos(t), size / 2 + 220 * np.sin(t)
        u = (xx - cx) * np.cos(t) + (yy - cy) * np.sin(t)
        v = -(xx - cx) * np.sin(t) + (yy - cy) * np.cos(t)
        out[(u / 26) ** 2 + (v / 15) ** 2 <= 1] = 255
    return out


def disc(size, centre, radius):
    yy, xx = np.indices((size, size))
    return np.hypot(xx - centre[0], yy - centre[1]) <= radius


def test_pith_ring_gives_way_to_the_enclosing_vessel_ring():
    best = anchor.best_anchor({'whole': nested_rings_mask()}, lumen_area=50, floor=100,
                              section=disc(700, (350, 350), 330))
    assert best['criteria']['enclosing_ring_preferred']
    assert best['count'] == 20
    assert best['radius'] == pytest.approx(220, rel=0.05)


def test_enclosing_ring_off_the_section_centre_is_not_preferred():
    best = anchor.best_anchor({'whole': nested_rings_mask()}, lumen_area=50, floor=100,
                              section=disc(700, (380, 350), 330))
    assert not best['criteria']['enclosing_ring_preferred']
    assert best['count'] == 8


def crowded_ring_mask(size=900):
    """Thirty vessels of slightly unequal size on a ring, and fifteen larger blobs in a row below
    it: the row takes enough of the MAX_BLOBS largest places to push the smallest vessels out."""
    yy, xx = np.indices((size, size))
    out = np.zeros((size, size), np.uint8)
    for k in range(30):
        t = 2 * np.pi * k / 30
        cx, cy = size / 2 + 200 * np.cos(t), size / 2 + 200 * np.sin(t)
        out[np.hypot(xx - cx, yy - cy) <= 14 + k % 3] = 255
    for i in range(15):
        out[np.hypot(xx - (45 + 55 * i), yy - 860) <= 22] = 255
    return out


def test_ring_is_completed_beyond_the_largest_candidates():
    best = anchor.best_anchor({'whole': crowded_ring_mask()}, lumen_area=50, floor=100)
    assert best['criteria']['completed_members'] > 0
    assert best['count'] == 30
    assert best['radius'] == pytest.approx(200, rel=0.05)


def test_anchor_ellipse_of_a_circular_ring_is_a_circle():
    cx, cy, a, b, _ = boundaries.anchor_ellipse(ring_mask())
    assert (cx, cy) == pytest.approx((200, 200), abs=1)
    assert a == pytest.approx(b, rel=0.02)


def test_change_points_of_a_step_profile():
    f = np.r_[np.zeros(40), np.ones(40), 3 * np.ones(40)][:, None]
    assert boundaries._segment(f, 3, 10) == [40, 80]


def test_ellipse_perimeter_of_a_circle():
    assert render.ellipse_perimeter(10, 10) == pytest.approx(2 * np.pi * 10, rel=1e-6)


def test_keep_largest_and_fill_holes():
    m = np.zeros((50, 50), np.uint8)
    m[5:25, 5:25] = 255
    m[12:16, 12:16] = 0          # a hole
    m[40:44, 40:44] = 255        # a smaller blob
    kept = masks.fill_holes(masks.keep_largest(m))
    assert kept[14, 14] == 255 and kept[42, 42] == 0
