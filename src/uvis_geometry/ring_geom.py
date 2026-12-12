##########################################################################################
# uvis_geometry/ring_geom.py
##########################################################################################
"""RING_GEOM: the backplanes of Saturn's ring plane.

Every column except the two EDGE_ON columns is computed wherever the line of sight
meets Saturn's equatorial (ring) plane in front of the spacecraft, at any radius, and is
NaN (or, for a flag, 255) elsewhere. The ring plane is OOPS's ``SATURN_RING_PLANE``.

How each column is defined, in OOPS terms:

* ``RING_RADIUS``; ``RING_LONGITUDE``, measured prograde from the ascending node of the
  ring plane on the J2000 equator.
* ``RING_AZIMUTH``: the angle, measured prograde, from the direction to the spacecraft
  to the local radial direction; 90 at the receding ansa and 270 at the approaching
  ansa.
* ``RING_HOUR_ANGLE``: longitude measured prograde from the antisolar direction.
* ``RING_INTERCEPT_DISTANCE``: from the ring intercept to the spacecraft.
* ``RING_EMISSION``, ``RING_INCIDENCE``: measured from the normal on the observed face,
  so the emission angle is at most 90 and the incidence angle exceeds 90 exactly when
  the observed face is unlit.
* ``SOLAR_ELEVATION``, ``SC_ELEVATION``: the elevation of the Sun and of the spacecraft
  above the ring plane at the intercept, positive on the north side.
* ``RING_PHASE_ANGLE``.
* ``IN_SATURN_SHADOW``: the ring intercept is in Saturn's shadow.
* ``IN_FRONT_OF_SATURN``: Saturn lies behind the ring intercept on the line of sight.
  It is 0 both where the ring point is hidden behind Saturn and where the line of sight
  misses Saturn. (OOPS's ``where_in_front`` is also true where it misses Saturn.)
* ``EDGE_ON_RADIUS``, ``EDGE_ON_ELEVATION``: the distance from Saturn's rotation axis to
  the point where the line of sight passes closest to it, and that point's height above
  the ring plane (OOPS's "ansa" surface). Filled only where the line of sight is within
  :data:`EDGE_ON_LIMIT` of the ring plane, whether or not it meets the plane.

The rings are "in view" (and RING_GEOM has a row) if some line of sight meets the ring
plane at a radius of :data:`RING_LIMIT` or less, at a point not hidden behind Saturn.
"""

import numpy as np
import oops

from ._arrays import as_degrees, as_flag, as_float, masked_arithmetic, unmasked
from .sampling import Sampling

__all__ = ['EDGE_ON_LIMIT', 'RING_LIMIT', 'RING_PLANE', 'ring_geom_chunk',
           'rings_in_view']

#: The OOPS body for Saturn's ring plane.
RING_PLANE = 'SATURN_RING_PLANE'

#: The outer radius, km, of the rings that count for the in-view test.
RING_LIMIT = 141_000.

#: The largest angle, degrees, between a line of sight and the ring plane at which the
#: EDGE_ON columns are filled.
EDGE_ON_LIMIT = 5.


def _line_of_sight_elevation(sampling: Sampling, zslice: slice) -> np.ndarray:
    """The angle in degrees between each line of sight and the ring plane, 0 to 90."""

    obs = sampling.obs
    time = sampling.time(zslice)                                   # (NT, nz, 1, 1)
    los = obs.fov.los_from_uv(oops.Pair(sampling.uv)).unit()       # (NYG, 5)
    los_j2000 = obs.frame.transform_at_time(time).unrotate(los)
    ring_frame = oops.Body.lookup(RING_PLANE).frame
    pole = ring_frame.transform_at_time(time).unrotate(oops.Vector3.ZAXIS)
    sine = np.abs(np.asarray(los_j2000.dot(pole).vals))
    return np.broadcast_to(np.degrees(np.arcsin(np.clip(sine, 0., 1.))),
                           sampling.chunk_shape(zslice))


def ring_geom_chunk(backplane: oops.Backplane, sampling: Sampling,
                    zslice: slice) -> dict[str, np.ndarray]:
    """The RING_GEOM columns for some of the readouts.

    Parameters:
        backplane: The Backplane of the readouts, from :meth:`Sampling.backplane`.
        sampling: The sampling of the window.
        zslice: The readouts that `backplane` covers.

    Returns:
        Every RING_GEOM column, each of shape ``(NT, nz, NYG, 5)``.
    """

    with masked_arithmetic():
        return _ring_geom_chunk(backplane, sampling, zslice)


def _ring_geom_chunk(backplane: oops.Backplane, sampling: Sampling,
                     zslice: slice) -> dict[str, np.ndarray]:
    shape = sampling.chunk_shape(zslice)
    key = RING_PLANE
    radius = backplane.ring_radius(key)
    meets = unmasked(radius, shape)

    saturn = unmasked(backplane.latitude('SATURN'), shape)     # line of sight meets it
    in_front = as_flag(backplane.where_in_front(key, 'SATURN'), True, shape) == 1
    in_front &= saturn

    edge_on = _line_of_sight_elevation(sampling, zslice) <= EDGE_ON_LIMIT
    edge_radius = as_float(backplane.ansa_radius(key + ':ANSA'), shape)
    edge_elevation = as_float(backplane.ansa_altitude(key + ':ANSA'), shape)
    edge_radius[~edge_on] = np.nan
    edge_elevation[~edge_on] = np.nan

    return {
        'RING_RADIUS': as_float(radius, shape),
        'RING_LONGITUDE': as_degrees(backplane.ring_longitude(key, reference='node'),
                                     shape, wrap=True),
        'RING_AZIMUTH': as_degrees(backplane.ring_azimuth(key, direction='obs'), shape,
                                   wrap=True),
        'RING_HOUR_ANGLE': as_degrees(backplane.ring_longitude(key, reference='sha'),
                                      shape, wrap=True),
        'RING_INTERCEPT_DISTANCE': as_float(backplane.distance(key), shape),
        'RING_EMISSION': as_degrees(backplane.ring_emission_angle(key, pole='observed'),
                                    shape),
        'RING_INCIDENCE': as_degrees(backplane.ring_incidence_angle(key, pole='observed'),
                                     shape),
        'SOLAR_ELEVATION': as_degrees(backplane.ring_elevation(key, direction='sun',
                                                               pole='north'), shape),
        'SC_ELEVATION': as_degrees(backplane.ring_elevation(key, direction='obs',
                                                            pole='north'), shape),
        'RING_PHASE_ANGLE': as_degrees(backplane.phase_angle(key), shape),
        'IN_SATURN_SHADOW': as_flag(backplane.where_inside_shadow(key, 'SATURN'), meets,
                                    shape),
        'IN_FRONT_OF_SATURN': as_flag(in_front, meets, shape),
        'EDGE_ON_RADIUS': edge_radius,
        'EDGE_ON_ELEVATION': edge_elevation,
    }


def rings_in_view(backplane: oops.Backplane, sampling: Sampling, zslice: slice) -> bool:
    """True if the readouts see the rings: see the module description.

    Parameters:
        backplane: The Backplane of the readouts, from :meth:`Sampling.backplane`.
        sampling: The sampling of the window.
        zslice: The readouts that `backplane` covers.

    Returns:
        True if some line of sight meets the ring plane within :data:`RING_LIMIT` at a
        point that is not behind Saturn.
    """

    shape = sampling.chunk_shape(zslice)
    with masked_arithmetic():
        radius = as_float(backplane.ring_radius(RING_PLANE), shape, dtype='float64')
        near = radius <= RING_LIMIT
        if not np.any(near):
            return False
        hidden = as_flag(backplane.where_in_back(RING_PLANE, 'SATURN'), True,
                         shape) == 1
    return bool(np.any(near & ~hidden))
