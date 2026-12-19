"""Regression tests for arbitrary contour pixelization."""
import numpy as np
import pandas as pd
import pytest
import astropy.units as u
from astropy.coordinates import SkyCoord
from mocpy import MOC
from skykatana import SkyMaskPipe


ORDER = 12
# A concave L, with a clearly excluded upper-right quadrant.
L_SHAPE = np.array([[50., -30.], [50.4, -30.], [50.4, -29.9],
                    [50.1, -29.9], [50.1, -29.6], [50., -29.6]])
OTHER = np.array([[50.05, -30.05], [50.25, -30.05], [50.25, -29.95],
                  [50.05, -29.95]])
DISJOINT = OTHER + [1., 0.]


def pipe():
    # Smaller coverage blocks for small, local tests.
    return SkyMaskPipe(order_cov=8, order_out=ORDER)


def pixels(mask):
    return np.sort(mask.valid_pixels)


def contains(mask, ra, dec):
    return bool(mask.get_values_pos(np.array([ra]), np.array([dec]), lonlat=True)[0])


def test_defaults_and_metadata():
    p = pipe()
    mask = p.build_contour_mask([L_SHAPE])
    assert p.contourmask is mask
    assert mask.nside_sparse == 2**14
    assert mask.nside_coverage == 2**8
    meta = p.stage_meta('contourmask')
    assert meta['n_contours'] == 1
    assert meta['order_sparse'] == 14
    assert meta['pixels'] == mask.n_valid > 0
    assert meta['area_deg2'] == pytest.approx(mask.get_valid_area(degrees=True))


def test_concave_and_native_moc():
    mask = pipe().build_contour_mask([L_SHAPE], order_sparse=ORDER)
    assert contains(mask, 50.05, -29.7)
    assert contains(mask, 50.25, -29.95)
    assert not contains(mask, 50.25, -29.75)
    ref = MOC.from_polygon_skycoord(SkyCoord(*L_SHAPE.T, unit='deg'), max_depth=ORDER)
    np.testing.assert_array_equal(pixels(mask), np.sort(ref.flatten()))


@pytest.mark.parametrize('bit_packed', [False, True])
@pytest.mark.parametrize('chunk_size', [1, 2, 1000])
def test_union_chunks_and_packing(bit_packed, chunk_size):
    p = pipe()
    data = [L_SHAPE, OTHER, DISJOINT, OTHER]
    expected = np.unique(np.concatenate([
        pixels(p.build_contour_mask([c], order_sparse=ORDER)) for c in data]))
    mask = p.build_contour_mask(data, order_sparse=ORDER, bit_packed=bit_packed,
                                chunk_size=chunk_size, n_threads=2,
                                output_stage='reflectionmask')
    assert p.reflectionmask is mask
    assert mask.is_bit_packed_map == bit_packed
    np.testing.assert_array_equal(pixels(mask), expected)


def test_wrap_reverse_and_repeated_vertices():
    c = np.array([[359.8, -0.2], [0.2, -0.2], [0.2, 0.2], [359.8, 0.2]])
    p = pipe()
    base = p.build_contour_mask([c], order_sparse=ORDER)
    assert contains(base, 0., 0.)
    assert contains(base, 359.95, 0.)
    assert not contains(base, 180., 0.)
    alternative = np.vstack([c[0], c, c[0]])
    alternative[alternative[:, 0] > 180, 0] -= 360
    original = alternative.copy()
    for vertices in [alternative, alternative[::-1]]:
        result = p.build_contour_mask([vertices], order_sparse=ORDER)
        np.testing.assert_array_equal(pixels(result), pixels(base))
    np.testing.assert_array_equal(alternative, original)


@pytest.mark.parametrize('packed', [False, True])
def test_empty_and_in_place(packed):
    p = pipe()
    mask = p.build_contour_mask([], order_sparse=ORDER, bit_packed=packed)
    assert mask.n_valid == 0
    assert p.pixelate_contours([L_SHAPE], mask, order=ORDER) is None
    before = pixels(mask)
    p.pixelate_contours([], mask, order=ORDER)
    np.testing.assert_array_equal(pixels(mask), before)
    p.pixelate_contours([OTHER], mask, order=ORDER)
    assert np.isin(before, pixels(mask)).all()
    with pytest.raises(ValueError, match='Contour 1'):
        p.pixelate_contours([DISJOINT, np.zeros((3, 2))], mask, order=ORDER)
    assert not contains(mask, 51.15, -30.)


@pytest.mark.parametrize('bad,exc', [
    (L_SHAPE, TypeError), ([L_SHAPE.tolist()], TypeError),
    ([np.zeros((3, 3))], ValueError), ([np.zeros((0, 2))], ValueError),
    ([np.zeros((3, 2))], ValueError),
    ([np.array([[0, 0], [1, 0], [2, 91]])], ValueError),
    ([np.array([[0, 0], [1, 0], [2, np.nan]])], ValueError),
    ([np.array([[0, 0], [1, 0], [2, np.inf]])], ValueError),
    ([np.full((3, 2), 'a')], ValueError),
])
def test_invalid_input(bad, exc):
    p = pipe()
    previous = p.build_contour_mask([L_SHAPE], order_sparse=ORDER)
    with pytest.raises(exc):
        p.build_contour_mask(bad, order_sparse=ORDER)
    assert p.contourmask is previous


@pytest.mark.parametrize('kwargs', [{'chunk_size': 0}, {'n_threads': 0},
                                    {'order_cov': 13}, {'order_cov': -1},
                                    {'order_sparse': 12.5},
                                    {'order_cov': 11, 'bit_packed': True}])
def test_invalid_options(kwargs):
    options = {'order_sparse': ORDER, **kwargs}
    with pytest.raises(ValueError):
        pipe().build_contour_mask([L_SHAPE], **options)


def test_circle_comparison():
    p = pipe()
    center = SkyCoord(50*u.deg, -30*u.deg)
    radius = 0.5*u.deg
    boundary = center.directional_offset_by(np.linspace(0, 360, 720, endpoint=False)*u.deg,
                                            radius)
    contour = np.column_stack([boundary.ra.deg, boundary.dec.deg])
    m = p.build_contour_mask([contour], order_sparse=14)
    c = p.build_circ_mask(pd.DataFrame({'ra': [50.], 'dec': [-30.], 'radius': [0.5]}),
                          order_sparse=14)
    a, b = pixels(m), pixels(c)
    iou = len(np.intersect1d(a, b)) / len(np.union1d(a, b))
    assert iou > 0.97


def test_ellipse_comparison():
    p = pipe()
    center = SkyCoord(50*u.deg, -30*u.deg)
    t = np.linspace(0, 2*np.pi, 720, endpoint=False)
    # PA = 0: major axis north, minor axis east. Use a small local ellipse.
    north, east = 0.5*np.cos(t), 0.25*np.sin(t)
    boundary = center.directional_offset_by(np.arctan2(east, north)*u.rad,
                                            np.hypot(east, north)*u.deg)
    contour = np.column_stack([boundary.ra.deg, boundary.dec.deg])
    m = p.build_contour_mask([contour], order_sparse=14)
    e = p.build_ellip_mask(pd.DataFrame({'ra': [50.], 'dec': [-30.], 'a': [0.5],
                                        'b': [0.25], 'pa': [0.]}), order_sparse=14)
    a, b = pixels(m), pixels(e)
    assert len(np.intersect1d(a, b)) / len(np.union1d(a, b)) > 0.95


def test_combine_and_roundtrip(tmp_path):
    p = pipe()
    outer = np.array([[49.9, -30.2], [50.6, -30.2], [50.6, -29.4], [49.9, -29.4]])
    footprint = p.build_contour_mask([outer], order_sparse=ORDER, output_stage='footmask')
    reflection = p.build_contour_mask([L_SHAPE], order_sparse=ORDER, bit_packed=True,
                                      output_stage='reflectionmask')
    combined = p.combine(positive=['footmask'], negative=['reflectionmask'],
                         order_out=ORDER, verbose=False)
    np.testing.assert_array_equal(pixels(combined), np.setdiff1d(pixels(footprint), pixels(reflection)))
    path = tmp_path / 'pipeline'
    p.write(path)
    recovered = SkyMaskPipe.read(path, max_workers=1, verbose=False)
    np.testing.assert_array_equal(pixels(recovered.reflectionmask), pixels(reflection))
    np.testing.assert_array_equal(pixels(recovered.mask), pixels(combined))
    assert recovered.stage_meta('reflectionmask')['n_contours'] == 1


def test_triangle():
    c = np.array([[50., -30.], [50.4, -30.], [50.2, -29.6]])
    mask = pipe().build_contour_mask([c], order_sparse=ORDER)
    assert contains(mask, 50.2, -29.85)
    assert not contains(mask, 50.38, -29.65)


def test_synthetic_100_square_degrees():
    # 100 adjoining ~1 deg² regions close to the equator.
    contours = [np.array([[ra, dec], [ra+1, dec], [ra+1, dec+1], [ra, dec+1]])
                for ra in range(45, 55) for dec in range(-5, 5)]
    p = SkyMaskPipe(order_cov=5, order_out=14)
    mask = p.build_contour_mask(contours, bit_packed=True, chunk_size=10)
    assert 99 < mask.get_valid_area(degrees=True) < 102
    assert contains(mask, 50., 0.)
    assert not contains(mask, 56., 0.)
