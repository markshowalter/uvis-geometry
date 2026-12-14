##########################################################################################
# tests/test_backplanes.py
##########################################################################################
"""GENERAL_GEOM, BODY_GEOM and RING_GEOM on the toy system, against independent
ray-tracing in tests/toy_system.py."""

from typing import Any

import numpy as np
import pytest

import tests.toy_system as toy
from uvis_geometry.body_geom import body_geom_chunk
from uvis_geometry.general_geom import general_geom_chunk, slit_angle, time_et
from uvis_geometry.ring_geom import RING_LIMIT, ring_geom_chunk, rings_in_view
from uvis_geometry.sampling import PIXEL_POINTS, Sampling
from uvis_geometry.schema import FLAG_NULL


def _setup(elevation: float, **kwargs: Any) -> tuple[Any, Sampling, Any, np.ndarray]:
    product = toy.toy_product(elevation, **kwargs)
    sampling = Sampling.for_observation(product.obs)
    los = toy.lines_of_sight(product, sampling.uv)                  # (NYG, 5, 3)
    return (product, sampling, sampling.backplane(), los)


def _angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    cos = np.sum(a * b, axis=-1) / np.linalg.norm(a, axis=-1) / np.linalg.norm(b, axis=-1)
    return np.degrees(np.arccos(np.clip(cos, -1., 1.)))


def _wrap(diff: np.ndarray, period: float = 360.) -> np.ndarray:
    return np.abs((diff + period / 2.) % period - period / 2.)


@pytest.mark.usefixtures('toy')
def test_general_geom() -> None:
    (_, sampling, backplane, los) = _setup(30.)
    assert np.array_equal(time_et(sampling), sampling.times)
    values = general_geom_chunk(backplane, sampling, slice(None))
    assert values['RA'].shape == values['DEC'].shape == (3, 4, 64, 5)
    ra = np.degrees(np.arctan2(los[..., 1], los[..., 0])) % 360.
    dec = np.degrees(np.arcsin(los[..., 2]))
    assert np.max(_wrap(values['RA'] - ra)) < 1.e-5
    assert np.max(np.abs(values['DEC'] - dec)) < 1.e-5


def _position_angle(ra1: float, dec1: float, ra2: float, dec2: float) -> float:
    """The position angle of point 2 from point 1, degrees east of north."""

    (a1, d1, a2, d2) = np.radians([ra1, dec1, ra2, dec2])
    y = np.sin(a2 - a1) * np.cos(d2)
    x = np.cos(d1) * np.sin(d2) - np.sin(d1) * np.cos(d2) * np.cos(a2 - a1)
    return float(np.degrees(np.arctan2(y, x)) % 360.)


@pytest.mark.usefixtures('toy')
@pytest.mark.parametrize('elevation', [0., 30.])
def test_slit_angle_of_the_toy(elevation: float) -> None:
    (_, sampling, backplane, _) = _setup(elevation)
    values = general_geom_chunk(backplane, sampling, slice(None))
    ends = np.array([[0.5, 0.], [0.5, 64.]])
    los = toy.lines_of_sight(toy.toy_product(elevation), ends)
    ra = np.degrees(np.arctan2(los[:, 1], los[:, 0]))
    dec = np.degrees(np.arcsin(los[:, 2]))
    expected = _position_angle(ra[0], dec[0], ra[1], dec[1])
    angle = _slit_angle(values['RA'], values['DEC'])
    assert 0. <= angle < 360.
    assert _wrap(np.array(angle - expected)) < 1.e-3


def _slit_angle(ra: np.ndarray, dec: np.ndarray) -> float:
    angle = slit_angle(ra, dec)
    assert angle is not None
    return angle


def _slit_on_sky(angle: float, *, nt: int = 3, nz: int = 5, nyg: int = 4,
                 ra0: float = 359.99, dec0: float = 20.) -> tuple[np.ndarray, np.ndarray]:
    """RA and DEC of a short slit whose +Y direction has position angle `angle`."""

    step = 1.e-3                                    # degrees per row
    v = np.array([v for (_, v) in PIXEL_POINTS])
    along = (np.arange(nyg)[:, None] + v) * step    # (NYG, 5)
    dec = dec0 + along * np.cos(np.radians(angle))
    ra = (ra0 + along * np.sin(np.radians(angle)) / np.cos(np.radians(dec0))) % 360.
    shape = (nt, nz, nyg, 5)
    return (np.broadcast_to(ra, shape).copy(), np.broadcast_to(dec, shape).copy())


@pytest.mark.parametrize('angle', [0., 30., 90., 180., 271.])
def test_slit_angle(angle: float) -> None:
    (ra, dec) = _slit_on_sky(angle)
    assert _wrap(np.array(_slit_angle(ra, dec) - angle)) < 1.e-3

    (ra, dec) = _slit_on_sky(angle, nyg=1)
    assert _wrap(np.array(_slit_angle(ra, dec) - angle)) < 1.e-3


def test_slit_angle_where_the_pointing_is_undefined() -> None:
    (ra, dec) = _slit_on_sky(45.)
    ra[:, 2] = np.nan                               # the middle readout
    dec[:, 0] = dec[:, 4] = 0.                      # wrong values farther away
    assert abs(_slit_angle(ra, dec) - 45.) < 1.e-3

    ra[:] = np.nan
    assert slit_angle(ra, dec) is None


@pytest.mark.usefixtures('toy')
@pytest.mark.parametrize('elevation', [0., 30.])
def test_body_geom_of_saturn(elevation: float) -> None:
    (_, sampling, backplane, los) = _setup(elevation)
    values = body_geom_chunk(backplane, 'SATURN', sampling, slice(None))
    for (name, array) in values.items():
        assert array.shape == (3, 4, 64, 5), name

    sc = toy.spacecraft_position(elevation)
    (t, point) = toy.spheroid_intercept(sc, los, toy.SATURN_POS, toy.SATURN_RADII)
    hit = ~np.isnan(t)
    assert 0 < np.sum(hit) < hit.size
    assert np.array_equal(~np.isnan(values['LAT_CENTRIC'][1, 2]), hit)

    def check(name: str, expected: np.ndarray, tol: float, period: float = 0.) -> None:
        got = values[name][:, :, hit].astype(float)
        diff = got - expected[hit]
        if period:
            diff = _wrap(diff, period)
        assert np.max(np.abs(diff)) < tol, name

    (x, y, z) = np.moveaxis(point, -1, 0)
    (a, _, c) = toy.SATURN_RADII
    check('LAT_CENTRIC', np.degrees(np.arctan2(z, np.hypot(x, y))), 1.e-4)
    check('LAT_GRAPHIC', np.degrees(np.arctan2(z * (a / c)**2, np.hypot(x, y))), 1.e-4)
    lon_west = -np.degrees(np.arctan2(y, x)) % 360.
    check('LON', lon_west, 1.e-4, 360.)
    # East of the sub-solar meridian (west longitude 180) is afternoon.
    hour_angle = (180. - lon_west + 180.) % 360.
    check('SOLAR_HOUR_ANGLE', hour_angle, 1.e-4, 360.)
    check('LOCAL_TIME', hour_angle / 15., 1.e-5, 24.)

    normal = np.stack([x / a**2, y / a**2, z / c**2], axis=-1)
    to_sc = (sc - toy.SATURN_POS) - point
    to_sun = -toy.SATURN_POS - point
    check('EMISSION_ANGLE', _angle(normal, to_sc), 1.e-4)
    check('INCIDENCE_ANGLE', _angle(normal, to_sun), 1.e-4)
    check('PHASE_ANGLE', _angle(to_sc, to_sun), 1.e-4)
    check('DISTANCE', t, 0.25)          # float32 resolves 0.125 km at 2e6 km

    assert np.all(values['RAYHEIGHT'][:, :, hit] == 0.)
    assert np.all(values['RAYHEIGHT'][:, :, ~hit] > 0.)
    for flag in ('RING_SHADOW_FLAG', 'BEHIND_RING_FLAG'):
        assert np.all(values[flag][:, :, ~hit] == FLAG_NULL)
        assert set(np.unique(values[flag][:, :, hit])) <= {0, 1}

    # Behind the main rings: the line of sight meets the ring plane, between the inner
    # edge of the C ring and the outer edge of the A ring, before it meets Saturn.
    (t_ring, ring_point) = toy.plane_intercept(sc, los, toy.SATURN_POS)
    radius = np.hypot(ring_point[..., 0], ring_point[..., 1])
    behind = hit & (t_ring < t) & (radius >= 74658.) & (radius <= 136780.)
    assert np.array_equal(values['BEHIND_RING_FLAG'][1, 2] == 1, behind)
    assert np.any(behind) == (elevation > 0.)


@pytest.mark.usefixtures('toy')
def test_rayheight_of_a_sphere() -> None:
    (_, sampling, backplane, los) = _setup(0.)
    values = body_geom_chunk(backplane, 'BIGMOON', sampling, slice(None))
    sc = toy.spacecraft_position(0.)
    center = toy.SATURN_POS + 0.5 * (sc - toy.SATURN_POS)
    miss = np.linalg.norm(np.cross(center - sc, los), axis=-1) - 2000.  # sphere: exact
    off_disk = miss > 0.
    got = values['RAYHEIGHT'][1, 2]
    assert np.max(np.abs(got[off_disk] - miss[off_disk])) < 0.5
    assert np.all(got[~off_disk] == 0.)

    # With surface=False, only RAYHEIGHT, and the same values.
    only = body_geom_chunk(backplane, 'BIGMOON', sampling, slice(None), surface=False)
    assert list(only) == ['RAYHEIGHT']
    assert np.array_equal(only['RAYHEIGHT'][:, :, off_disk],
                          values['RAYHEIGHT'][:, :, off_disk])


@pytest.mark.usefixtures('toy')
def test_ring_geom_seen_from_above() -> None:
    (_, sampling, backplane, los) = _setup(30.)
    assert rings_in_view(backplane, sampling, slice(None))
    values = ring_geom_chunk(backplane, sampling, slice(None))
    for (name, array) in values.items():
        assert array.shape == (3, 4, 64, 5), name

    sc = toy.spacecraft_position(30.)
    (t_ring, point) = toy.plane_intercept(sc, los, toy.SATURN_POS)
    meets = ~np.isnan(t_ring)
    assert np.array_equal(~np.isnan(values['RING_RADIUS'][1, 2]), meets)
    radius = np.hypot(point[..., 0], point[..., 1])
    assert np.nanmax(np.abs(values['RING_RADIUS'][1, 2] - radius)) < 0.1
    # float32 resolves 0.125 km at 2e6 km.
    assert np.nanmax(np.abs(values['RING_INTERCEPT_DISTANCE'][1, 2] - t_ring)) < 0.25

    # The toy ring plane is the J2000 equator, so its ascending node is undefined;
    # longitudes are checked only relative to one another.
    longitude = np.degrees(np.arctan2(point[..., 1], point[..., 0]))
    offset = (values['RING_LONGITUDE'][1, 2] - longitude)[meets]
    assert np.max(_wrap(offset - offset[0])) < 1.e-3

    # In front of Saturn: Saturn is on the line of sight, beyond the ring point.
    (t_saturn, _) = toy.spheroid_intercept(sc, los, toy.SATURN_POS, toy.SATURN_RADII)
    in_front = values['IN_FRONT_OF_SATURN'][1, 2]
    assert np.all(in_front[~meets] == FLAG_NULL)
    assert np.array_equal(in_front[meets] == 1, (t_ring < t_saturn)[meets])
    assert np.any(in_front == 1)
    assert np.any(in_front == 0)
    assert set(np.unique(values['IN_SATURN_SHADOW'][:, :, meets])) <= {0, 1}

    # 30 degrees from the ring plane: no edge-on values.
    assert np.all(np.isnan(values['EDGE_ON_RADIUS']))
    assert np.all(np.isnan(values['EDGE_ON_ELEVATION']))


@pytest.mark.usefixtures('toy')
def test_ring_geom_edge_on() -> None:
    (_, sampling, backplane, los) = _setup(0.)
    assert not rings_in_view(backplane, sampling, slice(None))
    values = ring_geom_chunk(backplane, sampling, slice(None))

    # The point where each line of sight passes closest to Saturn's pole axis.
    sc = toy.spacecraft_position(0.) - toy.SATURN_POS
    horizontal = los[..., :2]
    t = -np.sum(sc[:2] * horizontal, axis=-1) / np.sum(horizontal**2, axis=-1)
    radius = np.linalg.norm(sc[:2] + t[..., np.newaxis] * horizontal, axis=-1)
    height = sc[2] + t * los[..., 2]
    assert np.nanmax(np.abs(values['EDGE_ON_RADIUS'][1, 2] - radius)) < 0.5
    assert np.nanmax(np.abs(values['EDGE_ON_ELEVATION'][1, 2] - height)) < 0.5
    assert not np.any(np.isnan(values['EDGE_ON_RADIUS']))


@pytest.mark.usefixtures('toy')
def test_rings_in_view_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    (_, sampling, backplane, _) = _setup(30.)
    import uvis_geometry.ring_geom as ring_geom

    radius = backplane.ring_radius('SATURN_RING_PLANE')
    smallest = float(np.min(radius.vals[~np.broadcast_to(radius.mask, radius.shape)]))
    assert smallest < RING_LIMIT
    monkeypatch.setattr(ring_geom, 'RING_LIMIT', smallest - 1.)
    assert not rings_in_view(backplane, sampling, slice(None))
