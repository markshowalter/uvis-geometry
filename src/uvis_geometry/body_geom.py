##########################################################################################
# uvis_geometry/body_geom.py
##########################################################################################
"""BODY_GEOM: the spatial backplanes of one body.

Every column is computed where the line of sight meets the body's surface and is NaN
(or, for a flag, 255) elsewhere, except RAYHEIGHT, which is defined off the disk too.

How each column is defined, in OOPS terms:

* ``LAT_CENTRIC``, ``LAT_GRAPHIC``: :meth:`~oops.Backplane.latitude`, planetocentric
  and planetographic.
* ``LON``: IAU longitude, increasing west, 0 to 360.
* ``SOLAR_HOUR_ANGLE``: longitude measured east from the antisolar meridian, so 180 at
  the sub-solar meridian and increasing with time for a prograde rotator; ``LOCAL_TIME``
  is the same angle in hours. (OOPS's ``reference='sha'`` with ``direction='west'``
  runs the other way, so ``direction='east'`` is used.)
* ``EMISSION_ANGLE``, ``INCIDENCE_ANGLE``, ``PHASE_ANGLE``: at the surface intercept.
* ``DISTANCE``: from the surface intercept to the spacecraft.
* ``RAYHEIGHT``: the altitude above the surface of the point where the line of sight
  passes closest to the body (the OOPS limb altitude); 0 on the disk.
* ``RING_SHADOW_FLAG``: the surface point is in the shadow of Saturn's main rings
  (``SATURN_MAIN_RINGS``, the C ring through the A ring).
* ``BEHIND_RING_FLAG``: the main rings lie between the surface point and the
  spacecraft.
"""

import numpy as np
import oops

from ._arrays import as_degrees, as_flag, as_float, masked_arithmetic, unmasked
from .sampling import Sampling

__all__ = ['MAIN_RINGS', 'body_geom_chunk']

#: The OOPS body whose shadow and obscuration set the two ring flags.
MAIN_RINGS = 'SATURN_MAIN_RINGS'


def _rayheight(backplane: oops.Backplane, name: str, shape: tuple[int, ...],
               on_disk: np.ndarray | None) -> np.ndarray:
    """RAYHEIGHT: the limb altitude, 0 on the disk, never negative."""

    rayheight = as_float(backplane.limb_altitude(name + ':LIMB'), shape)
    if on_disk is not None:
        rayheight[on_disk] = 0.
    np.maximum(rayheight, 0., out=rayheight, where=~np.isnan(rayheight))
    return rayheight


def body_geom_chunk(backplane: oops.Backplane, name: str, sampling: Sampling,
                    zslice: slice, *, surface: bool = True) -> dict[str, np.ndarray]:
    """The BODY_GEOM columns of one body for some of the readouts.

    Parameters:
        backplane: The Backplane of the readouts, from :meth:`Sampling.backplane`.
        name: The registered body name.
        sampling: The sampling of the window.
        zslice: The readouts that `backplane` covers.
        surface: False if no line of sight of these readouts can meet the body, so
            that only RAYHEIGHT, which is defined off the disk, needs computing.

    Returns:
        Every BODY_GEOM column except NAME, each of shape ``(NT, nz, NYG, 5)``; only
        RAYHEIGHT if `surface` is False.
    """

    shape = sampling.chunk_shape(zslice)
    if not surface:
        return {'RAYHEIGHT': _rayheight(backplane, name, shape, None)}

    latitude = backplane.latitude(name, lat_type='centric')
    on_disk = unmasked(latitude, shape)

    hour_angle = as_degrees(backplane.longitude(name, reference='sha', direction='east'),
                            shape, wrap=True)

    with masked_arithmetic():
        shadow = backplane.where_inside_shadow(name, MAIN_RINGS)
        behind = backplane.where_in_back(name, MAIN_RINGS)

    return {
        'LAT_CENTRIC': as_degrees(latitude, shape),
        'LAT_GRAPHIC': as_degrees(backplane.latitude(name, lat_type='graphic'), shape),
        'LON': as_degrees(backplane.longitude(name), shape, wrap=True),
        'SOLAR_HOUR_ANGLE': hour_angle,
        'LOCAL_TIME': (hour_angle / np.float32(15.)).astype('float32'),
        'EMISSION_ANGLE': as_degrees(backplane.emission_angle(name), shape),
        'INCIDENCE_ANGLE': as_degrees(backplane.incidence_angle(name), shape),
        'PHASE_ANGLE': as_degrees(backplane.phase_angle(name), shape),
        'DISTANCE': as_float(backplane.distance(name), shape),
        'RAYHEIGHT': _rayheight(backplane, name, shape, on_disk),
        'RING_SHADOW_FLAG': as_flag(shadow, on_disk, shape),
        'BEHIND_RING_FLAG': as_flag(behind, on_disk, shape),
    }
