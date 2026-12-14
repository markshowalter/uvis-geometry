##########################################################################################
# tests/test_geometer.py
##########################################################################################
"""The Titan sample against Geometer, which computed the geometry in existing UVIS files.

Geometer's file for EUV2013_047_09_33 is not in the repository. Set
``UVIS_GEOMETER_TITAN`` to its path to run these tests; they also need SPICE.

Geometer evaluated its geometry at its own sample times, which begin 171.26 s before the
label's START_TIME, so the comparison computes ours at exactly those times. Geometer's
file differs from ours in layout:

* Each row is one readout; its time axis is ordered (middle, start, end).
* Its 64-row arrays hold the window's rows first (here 32) and -1000 after them; -1000
  also marks undefined values.
* Its spacecraft vectors are Saturn's position and velocity relative to the spacecraft,
  J2000; ours are the spacecraft's relative to each body.
* Its target RA and DEC are corrected for light time only. Ours are also corrected for
  stellar aberration, like its own pixel RA and DEC, which agree with ours; the
  difference is a nearly constant 1.7 arcsec.
* Its RAYHEIGHT is negative on the disk, where ours is 0. Off the disk it is off by up to
  120 km at a few time samples; ours agrees with a direct calculation to 0.2 km.
"""

import dataclasses
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits

from uvis_geometry.bodies import track_body
from uvis_geometry.body_geom import body_geom_chunk
from uvis_geometry.general_geom import general_geom_chunk, slit_angle
from uvis_geometry.products import load_product
from uvis_geometry.sampling import Sampling
from uvis_geometry.sc_geom import sc_geom_row

LABEL = Path(__file__).parent / 'data' / 'labels' / 'EUV2013_047_09_33.LBL'
GEOMETER = os.environ.get('UVIS_GEOMETER_TITAN', '')

#: Geometer's time-axis order, (middle, start, end), mapped to ours, (start, middle, end).
GEOMETER_TIMES = [1, 0, 2]

pytestmark = [
    pytest.mark.spice,
    pytest.mark.skipif(not Path(GEOMETER).is_file(),
                       reason='UVIS_GEOMETER_TITAN is not the path of a file'),
]


@pytest.fixture(scope='module')
def geometer() -> Iterator[fits.HDUList]:
    with fits.open(GEOMETER) as hdul:
        yield hdul


@pytest.fixture(scope='module')
def ours(geometer: fits.HDUList) -> dict[str, Any]:
    """Our values for the Titan sample at Geometer's sample times."""

    (product,) = load_product(LABEL)
    sampling = Sampling.for_observation(product.obs)
    times = np.array(geometer['TIME'].data['TIME_ET'], dtype=float)
    sampling = dataclasses.replace(sampling, times=times[:, GEOMETER_TIMES].T.copy())
    backplane = sampling.backplane()
    everything = slice(None)
    return {
        'sampling': sampling,
        'GENERAL': general_geom_chunk(backplane, sampling, everything),
        'TITAN': body_geom_chunk(backplane, 'TITAN', sampling, everything),
        'SC_TITAN': sc_geom_row(track_body('TITAN', sampling), sampling, product.window),
        'SC_SATURN': sc_geom_row(track_body('SATURN', sampling), sampling,
                                 product.window),
    }


def _geometer(hdul: fits.HDUList, extname: str, name: str, nyg: int = 32) -> np.ndarray:
    """A Geometer column in our axis order, (NT, NZ[, NYG[, 5]]), with NaN for -1000."""

    values = np.array(hdul[extname].data[name], dtype=float)
    values[values == -1000.] = np.nan
    values = np.moveaxis(values[:, GEOMETER_TIMES], 1, 0)
    if values.ndim > 2:
        values = values[:, :, :nyg]
    return values


def _points(values: np.ndarray) -> np.ndarray:
    """Our five-point values as floats; the point order is the same as Geometer's."""

    return np.asarray(values, dtype=float)


def _separation(ra1: np.ndarray, dec1: np.ndarray, ra2: np.ndarray,
                dec2: np.ndarray) -> np.ndarray:
    """Angular separations in arcseconds."""

    (ra1, dec1, ra2, dec2) = (np.radians(x) for x in (ra1, dec1, ra2, dec2))
    cos = (np.sin(dec1) * np.sin(dec2)
           + np.cos(dec1) * np.cos(dec2) * np.cos(ra1 - ra2))
    return np.degrees(np.arccos(np.clip(cos, -1., 1.))) * 3600.


def _differences(ours: np.ndarray, theirs: np.ndarray, period: float = 0.) -> np.ndarray:
    """Absolute differences where both are defined."""

    both = np.isfinite(ours) & np.isfinite(theirs)
    diff = ours[both] - theirs[both]
    if period:
        diff = (diff + period / 2.) % period - period / 2.
    return np.abs(diff)


def test_pixel_directions(ours: dict[str, Any], geometer: fits.HDUList) -> None:
    general = ours['GENERAL']
    separation = _separation(_points(general['RA']), _points(general['DEC']),
                             _geometer(geometer, 'FOV_GEOM', 'RA'),
                             _geometer(geometer, 'FOV_GEOM', 'DEC'))
    assert np.median(separation) < 0.2
    assert np.max(separation) < 5.          # 1/40 pixel; the end of the last readout


def test_slit_angle(ours: dict[str, Any], geometer: fits.HDUList) -> None:
    general = ours['GENERAL']
    angle = slit_angle(_points(general['RA']), _points(general['DEC']))
    theirs = slit_angle(_geometer(geometer, 'FOV_GEOM', 'RA'),
                        _geometer(geometer, 'FOV_GEOM', 'DEC'))
    assert angle is not None
    assert theirs is not None
    assert abs(angle - theirs) < 0.01


def test_titan_surface(ours: dict[str, Any], geometer: fits.HDUList) -> None:
    titan = ours['TITAN']
    lat = _points(titan['LAT_CENTRIC'])
    lat_geometer = _geometer(geometer, 'FOV_GEOM', 'LAT')
    on_disk = np.isfinite(lat)
    assert np.mean(on_disk != np.isfinite(lat_geometer)) < 0.002   # only at the limb
    assert np.median(_differences(lat, lat_geometer)) < 0.1
    longitude = _differences(_points(titan['LON']),
                             _geometer(geometer, 'FOV_GEOM', 'LON'), 360.)
    assert np.median(longitude) < 0.1

    # Geometer gives these at pixel centers only, and off the disk too.
    center = on_disk[..., 0]
    for name in ('EMISSION_ANGLE', 'INCIDENCE_ANGLE', 'PHASE_ANGLE'):
        theirs = np.where(center, _geometer(geometer, 'FOV_GEOM', name), np.nan)
        diff = _differences(np.asarray(titan[name][..., 0], dtype=float), theirs)
        assert np.median(diff) < 0.1, name
    phase = np.where(center, _geometer(geometer, 'FOV_GEOM', 'PHASE_ANGLE'), np.nan)
    assert np.max(_differences(np.asarray(titan['PHASE_ANGLE'][..., 0], dtype=float),
                               phase)) < 0.01
    distance = np.where(center, _geometer(geometer, 'FOV_GEOM', 'LOS'), np.nan)
    assert np.median(_differences(np.asarray(titan['DISTANCE'][..., 0], dtype=float),
                                  distance)) < 3.

    rayheight = np.where(center, np.nan, _geometer(geometer, 'FOV_GEOM', 'RAYHEIGHT'))
    assert np.median(_differences(np.asarray(titan['RAYHEIGHT'][..., 0], dtype=float),
                                  rayheight)) < 3.


def test_sub_points_and_vectors(ours: dict[str, Any], geometer: fits.HDUList) -> None:
    titan = ours['SC_TITAN']
    for (name, column, tol) in [
        ('SUB_SC_LAT', 'SUB_SC_LAT_CENTRIC', 0.005),
        ('SUB_SC_LON', 'SUB_SC_LON', 0.005),
        ('SUB_SOLAR_LAT', 'SUB_SOLAR_LAT_CENTRIC', 0.005),
        ('SUB_SOLAR_LON', 'SUB_SOLAR_LON', 0.005),
        ('SC_ALTITUDE', 'SC_ALTITUDE', 0.5),
    ]:
        diff = _differences(np.asarray(titan[column], dtype=float),
                            _geometer(geometer, 'SC_GEOM', name), 360. * (tol < 1.))
        assert np.max(diff) < tol, name

    # Geometer's vectors are Saturn's, relative to the spacecraft.
    saturn = ours['SC_SATURN']
    for (name, tol) in [('VX_SC', 0.5), ('VY_SC', 0.5), ('VZ_SC', 0.5),
                        ('VEL_X_SC_RATE', 1.e-3), ('VEL_Y_SC_RATE', 1.e-3),
                        ('VEL_Z_SC_RATE', 1.e-3)]:
        diff = _differences(-np.asarray(saturn[name], dtype=float),
                            _geometer(geometer, 'SC_GEOM', name))
        assert np.max(diff) < tol, name


def test_target_direction(ours: dict[str, Any], geometer: fits.HDUList) -> None:
    titan = ours['SC_TITAN']
    separation = _separation(np.asarray(titan['CENTER_RA'], dtype=float),
                             np.asarray(titan['CENTER_DEC'], dtype=float),
                             _geometer(geometer, 'TARGET_GEOM', 'TARGET_RA'),
                             _geometer(geometer, 'TARGET_GEOM', 'TARGET_DEC'))
    assert np.max(separation) < 2.5          # stellar aberration, in ours only
    phase = _differences(np.asarray(titan['CENTER_PHASE_ANGLE'], dtype=float),
                         _geometer(geometer, 'TARGET_GEOM', 'TARGET_PHASE_ANGLE'))
    assert np.max(phase) < 0.001


def test_geometer_times_start_early(ours: dict[str, Any]) -> None:
    (product,) = load_product(LABEL)
    label_start = Sampling.for_observation(product.obs).times[0, 0]
    assert ours['sampling'].times[0, 0] - label_start == pytest.approx(-171.26, abs=0.01)
