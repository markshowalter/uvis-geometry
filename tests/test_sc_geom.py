##########################################################################################
# tests/test_sc_geom.py
##########################################################################################

from typing import Any

import numpy as np
import pytest

import tests.toy_system as toy
from uvis_geometry.bodies import BodyTrack, Tracker
from uvis_geometry.products import Window
from uvis_geometry.sampling import Sampling
from uvis_geometry.sc_geom import body_states, center_crossing, sc_geom_row


@pytest.mark.usefixtures('toy')
@pytest.mark.parametrize('elevation', [0., 30.])
def test_sc_geom_row_of_saturn(elevation: float) -> None:
    product = toy.toy_product(elevation)
    sampling = Sampling.for_observation(product.obs)
    track = Tracker(sampling).track('SATURN')
    row = sc_geom_row(track, sampling, product.window)

    def check(name: str, expected: float, tol: float = 1.e-4) -> None:
        values = row[name]
        assert values.shape == (3, 4)
        assert values.dtype == np.float32
        assert values == pytest.approx(expected, abs=tol), name

    # The spacecraft is above east longitude 270 (west 90); the Sun above 180 (west
    # 180), so the sub-spacecraft point is 90 degrees east of noon: 18 h.
    check('SUB_SC_LAT_CENTRIC', elevation)
    graphic = np.degrees(np.arctan(np.tan(np.radians(elevation)) * (60268. / 54364.)**2))
    check('SUB_SC_LAT_GRAPHIC', graphic)
    check('SUB_SC_LON', 90.)
    check('SUB_SOLAR_LAT_CENTRIC', 0.)
    check('SUB_SOLAR_LAT_GRAPHIC', 0.)
    check('SUB_SOLAR_LON', 180.)
    check('SUB_SC_LOCAL_TIME', 18.)
    check('CENTER_PHASE_ANGLE', 90.)
    check('CENTER_RA', 90.)
    check('CENTER_DEC', -elevation)

    e = np.radians(elevation)
    check('VX_SC', 0., tol=1.e-3)
    check('VY_SC', -toy.DISTANCE * np.cos(e), tol=1.)
    check('VZ_SC', toy.DISTANCE * np.sin(e), tol=1.)
    for axis in 'XYZ':
        check(f'VEL_{axis}_SC_RATE', 0., tol=1.e-5)

    # The altitude along the surface normal through the spacecraft.
    expected = _altitude(toy.DISTANCE * np.array([0., -np.cos(e), np.sin(e)]))
    check('SC_ALTITUDE', expected, tol=1.)

    assert row['NAME'] == 'SATURN'
    assert row['PROJECTED_DIAMETER'] == pytest.approx(60.268, rel=1.e-6)
    assert row['CENTER_Y'] == pytest.approx(31.5, abs=1.e-3)     # rows 31 and 32
    assert -0.5 <= row['CENTER_Z'] <= 3.5
    assert row['FULLY_INSIDE_FLAG'] == 0                         # never swept


def _altitude(pos: np.ndarray) -> float:
    """Distance from `pos` to the Saturn spheroid, by brute force."""

    (a, _, c) = toy.SATURN_RADII
    lat = np.linspace(-np.pi / 2., np.pi / 2., 200001)
    rho = np.hypot(pos[0], pos[1])
    return float(np.min(np.hypot(a * np.cos(lat) - rho, c * np.sin(lat) - pos[2])))


@pytest.mark.usefixtures('toy')
def test_body_states_of_a_moon() -> None:
    product = toy.toy_product(0.)
    sampling = Sampling.for_observation(product.obs)
    track = Tracker(sampling).track('BIGMOON')
    (position, velocity, altitude) = body_states(track, sampling)
    assert position.shape == velocity.shape == (3, 4, 3)
    assert position[0, 0] == pytest.approx([0., -toy.DISTANCE / 2., 0.], abs=1.e-3)
    assert altitude == pytest.approx(toy.DISTANCE / 2. - 2000., abs=1.e-3)


def _crossing_track(u: Any, v: Any, radius: float = 100.) -> BodyTrack:
    u = np.asarray(u, dtype=float)
    v = np.broadcast_to(np.asarray(v, dtype=float), u.shape)
    return BodyTrack('X', None, np.zeros(u.shape), np.zeros(u.shape),
                     np.full(u.shape, 1.e6), u, np.array(v), radius, radius)


# Radius 100 km at 1e6 km: 0.05 slit widths and 0.1 rows. NT = 3, so the three samples
# of readout z are at z - 0.5, z and z + 0.5.
@pytest.mark.usefixtures('toy')
@pytest.mark.parametrize(('u', 'v', 'expected'), [
    # Swept from u = -1 to +2 during readout 1, crossing u = 0.5 at its midtime, at
    # window row 12, which is detector row 13 + 12 - 0.5.
    ([[9., -1.], [9., 0.5], [9., 2.]], [[9., 10.], [9., 12.], [9., 14.]],
     (24.5, 1., 1)),
    # The same, but crossing 40% of the way from the middle sample to the last.
    ([[9., -1.], [9., -0.5], [9., 2.]], 10., (22.5, 1.2, 1)),
    # Swept, but the disk straddles the end of the window: not fully inside.
    ([[-1.], [0.5], [2.]], 0.05, (12.55, 0., 0)),
    # Crossing but never fully clear of the slit on one side.
    ([[0.], [0.5], [2.]], 10., (22.5, 0., 0)),
    # The first crossing is beyond the window; the second, in readout 1, is used.
    ([[-1., -1.], [2., 0.5], [3., 2.]], [[80., 10.], [80., 10.], [80., 10.]],
     (22.5, 1., 1)),
    # Only crossings beyond the window, but it sits in the slit, nearest the middle at
    # the end of readout 1.
    ([[-1., 0.4], [2., 0.45], [3., 0.48]], [[80., 10.], [80., 10.], [80., 10.]],
     (22.5, 1.5, 0)),
    # Never in the slit within the window rows.
    ([[-1.], [2.], [3.]], 80., (np.nan, np.nan, 0)),
    ([[-3.], [-2.], [-1.]], 10., (np.nan, np.nan, 0)),
])
def test_center_crossing(u: Any, v: Any, expected: tuple[float, float, int]) -> None:
    u_array = np.asarray(u, dtype=float)
    product = toy.toy_product(0., nz=u_array.shape[1], ymin=13, ymax=44)
    sampling = Sampling.for_observation(product.obs)
    window = Window(0, 1, 0, 1023, 13, 44, 1, 1)
    (center_y, center_z, fully_inside) = center_crossing(_crossing_track(u, v),
                                                         sampling, window)
    assert center_y == pytest.approx(expected[0], nan_ok=True)
    assert center_z == pytest.approx(expected[1], nan_ok=True)
    assert fully_inside == expected[2]
