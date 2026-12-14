##########################################################################################
# tests/toy_system.py
##########################################################################################
"""A toy Saturn system for testing the geometry without SPICE.

Everything is stationary (except for a negligible drift; see :data:`DRIFT`), so light
time changes nothing but the time tags and there is no aberration. Saturn sits at
:data:`SATURN_POS` with its IAU frame equal to J2000 (up to a negligible spin; see
:data:`SPIN_RATE`), so its pole is +z. The Sun is at the solar-system barycenter, so
sunlight arrives at Saturn traveling along +x: the sub-solar point is at east longitude
180 (west longitude 180).

The spacecraft is at distance :data:`DISTANCE` from Saturn's center, in the direction
``(0, -cos e, sin e)`` for an elevation angle e above the ring plane, and the UVIS
boresight points at Saturn's center. The slit runs north-south: FOV u (across the slit)
runs along -x and v (along the slit) runs toward +z, tilted with the elevation.

Moons:

* ``BIGMOON``: radius 2000 km, in front of Saturn's center, half way to the spacecraft,
  so it is in the field of view.
* ``FARMOON``: radius 2000 km, far off to the side, out of the field of view.
* ``MOONLET``: radius 0.2 km, half way to the spacecraft but slightly off center, in the
  field of view but much smaller than half a pixel.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import numpy as np
import oops

from uvis_geometry.products import Window, WindowObservation

SATURN_POS = np.array([1.4e9, 0., 0.])
SATURN_RADII = (60268., 60268., 54364.)
DISTANCE = 2.e6
SLIT = (0.002, 0.001)               # slit width and row height, radians
T0 = 1.e8                           # start time, seconds TDB
STRIDE = 10.


#: The velocity of the spacecraft and of every body, km/s. OOPS masks the apparent
#: direction of light arriving at anything whose velocity is exactly zero, so
#: everything drifts, negligibly.
DRIFT = (1.e-6, 0., 0.)

#: Saturn's GM, km^3/s^2. OOPS needs it for the apparent ring geometry, which allows for
#: the orbital motion of the ring particles.
SATURN_GM = 37931207.


def _fixed(pos: Any) -> Any:
    position = oops.Vector3(pos)
    position.insert_deriv('t', oops.Vector3(DRIFT))
    return oops.path.LinearPath(position, T0, 'SSB', frame='J2000')


#: The spin rate of every body, rad/s. OOPS cannot tabulate a ring frame built on a
#: frame that never changes, so the bodies spin, negligibly.
SPIN_RATE = 1.e-12


def _body(name: str, pos: Any, radius: float, parent: Any, keywords: list[str],
          radii: tuple[float, float, float] | None = None) -> Any:
    path = _fixed(pos)
    frame = oops.frame.SpinFrame(0., SPIN_RATE, T0, 'z', 'J2000')
    body = oops.Body(name, path, frame, parent)
    radii = radii or (radius, radius, radius)
    body.apply_surface(oops.surface.Spheroid(path, frame, radii), max(radii))
    body.add_keywords(keywords)
    return body


def spacecraft_position(elevation_deg: float) -> np.ndarray:
    """The spacecraft position relative to the SSB for a given elevation angle."""

    e = np.radians(elevation_deg)
    return SATURN_POS + DISTANCE * np.array([0., -np.cos(e), np.sin(e)])


def instrument_cmatrix(elevation_deg: float) -> np.ndarray:
    """The rotation from J2000 to the instrument frame: +z toward Saturn's center."""

    e = np.radians(elevation_deg)
    z = np.array([0., np.cos(e), -np.sin(e)])       # boresight, toward Saturn
    x = np.array([-1., 0., 0.])                     # across the slit
    y = np.cross(z, x)                              # along the slit, toward +z
    return np.array([x, y, z])


def _clear_backplane_caches() -> None:
    """Clear OOPS Backplane's class-level caches, which hold bodies and surfaces looked
    up by name and so must not outlive a swap of the body registry."""

    for name in dir(oops.Backplane):
        cache_clear = getattr(getattr(oops.Backplane, name, None), 'cache_clear', None)
        if cache_clear is not None:
            cache_clear()


@contextmanager
def toy_saturn() -> Iterator[None]:
    """Replace OOPS's body registry with the toy system for the duration."""

    saved = dict(oops.Body.BODY_REGISTRY)
    oops.Body.BODY_REGISTRY.clear()
    _clear_backplane_caches()
    try:
        sun = oops.Body('SUN', oops.Path.SSB, 'J2000')
        sun.add_keywords(['STAR'])
        saturn = _body('SATURN', SATURN_POS, 60268., sun, ['PLANET'], SATURN_RADII)
        saturn.apply_gravity(oops.gravity.OblateGravity(SATURN_GM))
        oops.Body.define_ring('SATURN', 'SATURN_RING_PLANE', None, [])
        oops.Body.define_ring('SATURN', 'SATURN_MAIN_RINGS', (74658., 136780.), [])
        mid = SATURN_POS + 0.5 * (spacecraft_position(0.) - SATURN_POS)
        _body('BIGMOON', mid, 2000., saturn, ['SATELLITE'])
        _body('FARMOON', SATURN_POS + np.array([0., 0., 5.e6]), 2000., saturn,
              ['SATELLITE'])
        _body('MOONLET', mid + np.array([0., 0., 20.]), 0.2, saturn, ['SATELLITE'])
        yield
    finally:
        oops.Body.BODY_REGISTRY.clear()
        oops.Body.BODY_REGISTRY.update(saved)
        _clear_backplane_caches()


#: The PRODUCT_ID and SPICE kernel names recorded in the toy product's subfields.
PRODUCT_ID = 'EUV2099_001_00_00'
KERNELS = ('naif0012.tls', 'cas00172.tsc', 'cas_v44.tf', 'sat441.bsp', '13043_13048ra.bc')

#: The label values recorded in the toy product's subfields.
LABEL: dict[str, Any] = {
    'PRODUCT_ID': PRODUCT_ID,
    'OBSERVATION_ID': 123456,
    'MISSION_PHASE_NAME': 'XXM',
    'TARGET_NAME': 'SATURN',
    'START_TIME': '2013-047T09:34:00.519',
    'STOP_TIME': '2013-047T09:34:40.519',
    'SPACECRAFT_CLOCK_START_COUNT': '1/1739701703.128',
    'SPACECRAFT_CLOCK_STOP_COUNT': '1/1739701743.128',
    'INTEGRATION_DURATION': STRIDE,
}


def toy_product(elevation_deg: float = 0., *, nz: int = 4, ymin: int = 0,
                ymax: int = 63, target: str = 'SATURN',
                frame: Any = None, label: dict[str, Any] | None = None,
                ) -> WindowObservation:
    """A geometry observation of the toy system.

    Parameters:
        elevation_deg: The spacecraft's elevation above the ring plane.
        nz: The number of readouts.
        ymin: The first detector row of the window.
        ymax: The last detector row of the window.
        target: The target name in the subfields.
        frame: The instrument frame; None for the fixed pointing at Saturn.
        label: The label values; None for :data:`LABEL`.

    Returns:
        A WindowObservation whose obs is the geometry observation of the window.
    """

    window = Window(0, 1, 0, 1023, ymin, ymax, 1, 1)
    cadence = oops.cadence.Metronome(T0, STRIDE, STRIDE, nz)
    fov: Any = oops.fov.FlatFOV(SLIT, (1, 64))
    if (ymin, ymax) != (0, 63):
        fov = oops.fov.SliceFOV(fov, (0, ymin), (1, window.nyg))
    if frame is None:
        frame = oops.frame.Cmatrix(instrument_cmatrix(elevation_deg), 'J2000')
    subfields: dict[str, Any] = {'target': target, 'window': window, 'detector': 'EUV',
                                 'label_dict': dict(LABEL if label is None else label),
                                 'spice_kernels': list(KERNELS)}
    obs = oops.observation.TimedImage(('v', 'ut'), cadence=cadence, fov=fov,
                                      path=_fixed(spacecraft_position(elevation_deg)),
                                      frame=frame, **subfields)
    return WindowObservation(window, obs, obs)


##########################################################################################
# Independent calculations, for comparison with the pipeline's results
##########################################################################################

def lines_of_sight(product: WindowObservation, uv: np.ndarray) -> np.ndarray:
    """Unit J2000 lines of sight for FOV coordinates `uv` (shape (..., 2))."""

    los = product.obs.fov.los_from_uv(oops.Pair(uv)).unit().vals    # instrument frame
    cmatrix = np.asarray(product.obs.frame.transform_at_time(T0).matrix.vals)
    return np.einsum('ji,...j->...i', cmatrix, los)


def spheroid_intercept(origin: np.ndarray, los: np.ndarray, center: np.ndarray,
                       radii: tuple[float, float, float],
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Where rays from `origin` along unit vectors `los` first meet a spheroid.

    Returns:
        (t, point): the distance along each ray (NaN where it misses) and the point
        relative to the spheroid's center.
    """

    scale = 1. / np.asarray(radii)
    p = (origin - center) * scale
    d = los * scale
    a = np.sum(d * d, axis=-1)
    b = 2. * np.sum(p * d, axis=-1)
    c = np.sum(p * p, axis=-1) - 1.
    disc = b * b - 4. * a * c
    with np.errstate(invalid='ignore'):
        t = (-b - np.sqrt(disc)) / (2. * a)
    t = np.where((disc >= 0.) & (t > 0.), t, np.nan)
    point = (origin - center) + t[..., np.newaxis] * los
    return (t, point)


def plane_intercept(origin: np.ndarray, los: np.ndarray, center: np.ndarray,
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Where rays meet the plane z = center z, ahead of the origin.

    Returns:
        (t, point): the distance along each ray (NaN where there is none) and the point
        relative to `center`.
    """

    with np.errstate(divide='ignore', invalid='ignore'):
        t = (center[2] - origin[2]) / los[..., 2]
    t = np.where(t > 0., t, np.nan)
    point = (origin - center) + t[..., np.newaxis] * los
    return (t, point)
