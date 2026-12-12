##########################################################################################
# uvis_geometry/sc_geom.py
##########################################################################################
"""SC_GEOM: the spacecraft and body-center geometry of one body.

The time-series columns have the shape ``(NT, NZ)``; the last four are scalars.

* ``SUB_SC_*`` and ``SUB_SOLAR_*``: the sub-spacecraft and sub-solar points,
  planetocentric and planetographic latitude, IAU west longitude.
* ``SC_ALTITUDE``: the distance from the spacecraft to the nearest point on the surface
  (along the surface normal through the spacecraft).
* ``VX_SC``, ``VY_SC``, ``VZ_SC`` and ``VEL_X_SC_RATE``, ``VEL_Y_SC_RATE``,
  ``VEL_Z_SC_RATE``: the spacecraft position and velocity relative to the body center,
  J2000, with the body center taken at the time the light the spacecraft receives left
  it.
* ``CENTER_RA``, ``CENTER_DEC``: the apparent direction of the body center, corrected
  for light time and stellar aberration.
* ``CENTER_PHASE_ANGLE``; ``SUB_SC_LOCAL_TIME``: the local time, in hours, at the
  sub-spacecraft point, defined as for ``LOCAL_TIME`` in BODY_GEOM.
* ``PROJECTED_DIAMETER``: twice the largest equatorial radius over the distance of the
  center at the observation's midtime, in units of the smaller angular dimension of an
  unbinned pixel.
* ``CENTER_Y``, ``CENTER_Z``: where the body center crosses the middle of the slit
  (``u = 0.5``) during an integration: the detector row (0 is the center of detector
  row 0, so IMG_YMIN is added to the window row) and the readout index (0 is the middle
  of readout 0, so a readout spans -0.5 to 0.5 about its index). Only crossings at
  which the disk overlaps the window rows count, and the first of them is used. If
  there is none, but at some time sample the center lies in the slit and the disk
  overlaps the window rows, the sample nearest the middle of the slit is used;
  otherwise both are NaN.
* ``FULLY_INSIDE_FLAG``: 1 if, at that crossing, the whole disk lies within the window
  rows, and the slit swept across the whole disk: at some time sample the disk lies
  entirely on one side of the slit and at another entirely on the other side.
"""

from typing import Any

import numpy as np
import oops

from ._arrays import as_degrees, as_float
from .bodies import BodyTrack, center_backplane, quick_options
from .products import Window
from .sampling import Sampling

__all__ = ['body_states', 'center_crossing', 'sc_geom_row']


def body_states(track: BodyTrack, sampling: Sampling,
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The spacecraft position and velocity relative to the body, and its altitude.

    Parameters:
        track: The track of the body.
        sampling: The sampling of the window.

    Returns:
        A tuple (position, velocity, altitude): the position in km and the velocity in
        km/s, J2000, each of shape ``(NT, NZ, 3)``; the altitude in km, shape
        ``(NT, NZ)``.
    """

    shape = sampling.times.shape
    obs = sampling.obs
    time = oops.Scalar(sampling.times)
    event = oops.Event(time, oops.Vector3.ZERO, obs.path, 'J2000')
    (body_event, _) = track.body.path.photon_to_event(event, quick=quick_options())

    spacecraft = obs.path.event_at_time(time).wrt_ssb(derivs=False)
    center = track.body.path.event_at_time(body_event.time).wrt_ssb(derivs=False)
    position = spacecraft.pos - center.pos
    velocity = spacecraft.vel - center.vel

    # The altitude, in the body's frame at the time the light left it.
    local = track.body.frame.transform_at_time(body_event.time).rotate(position)
    surface = track.body.surface
    if hasattr(surface, 'intercept_normal_to'):
        point = surface.intercept_normal_to(local)
        altitude = np.asarray((local - point).norm().vals)
    else:
        altitude = np.asarray(local.norm().vals) - track.radius    # pragma: no cover

    return (np.broadcast_to(position.vals, shape + (3,)),
            np.broadcast_to(velocity.vals, shape + (3,)),
            np.broadcast_to(altitude, shape))


def center_crossing(track: BodyTrack, sampling: Sampling, window: Window,
                    ) -> tuple[float, float, int]:
    """CENTER_Y, CENTER_Z and FULLY_INSIDE_FLAG; see the module description.

    Parameters:
        track: The track of the body.
        sampling: The sampling of the window.
        window: The window, for IMG_YMIN.

    Returns:
        A tuple (center_y, center_z, fully_inside).
    """

    nt = sampling.nt
    nyg = sampling.nyg
    (u, v) = (track.u, track.v)                                    # (NT, NZ)
    (ru, rv) = track.radius_uv(sampling)

    # The readout coordinate of each sample: -0.5 to 0.5 about the readout index.
    zcoord = (np.arange(sampling.nz)[np.newaxis, :]
              + np.linspace(-0.5, 0.5, nt)[:, np.newaxis])

    # Crossings between consecutive samples of each integration, in time order.
    du = u - 0.5
    (k, z) = np.nonzero((du[:-1] * du[1:] <= 0.) & (du[:-1] != du[1:]))
    order = np.lexsort((k, z))
    (k, z) = (k[order], z[order])
    frac = du[k, z] / (du[k, z] - du[k + 1, z])
    v_cross = v[k, z] + frac * (v[k + 1, z] - v[k, z])
    z_cross = zcoord[k, z] + frac * (zcoord[k + 1, z] - zcoord[k, z])
    rv_cross = rv[k, z] + frac * (rv[k + 1, z] - rv[k, z])
    touching = (v_cross >= -rv_cross) & (v_cross <= nyg + rv_cross)
    if np.any(touching):
        i = int(np.argmax(touching))
        (v_c, z_c, rv_c) = (float(v_cross[i]), float(z_cross[i]), float(rv_cross[i]))
        crossed = True
    else:
        in_slit = (u >= 0.) & (u <= 1.) & (v >= -rv) & (v <= nyg + rv)
        if not np.any(in_slit):
            return (np.nan, np.nan, 0)
        index = np.unravel_index(np.argmin(np.where(in_slit, np.abs(du), np.inf)),
                                 u.shape)
        (v_c, z_c, rv_c) = (float(v[index]), float(zcoord[index]), float(rv[index]))
        crossed = False

    center_y = window.img_ymin + v_c - 0.5
    within_rows = (v_c - rv_c >= 0.) and (v_c + rv_c <= nyg)
    swept = bool(np.any(u + ru <= 0.)) and bool(np.any(u - ru >= 1.))
    fully_inside = int(crossed and within_rows and swept)
    return (center_y, z_c, fully_inside)


def sc_geom_row(track: BodyTrack, sampling: Sampling, window: Window,
                backplane: Any = None) -> dict[str, Any]:
    """The SC_GEOM row of one body.

    Parameters:
        track: The track of the body.
        sampling: The sampling of the window.
        window: The window.
        backplane: A Backplane from :func:`~uvis_geometry.bodies.center_backplane`, to
            share between bodies; None to make one.

    Returns:
        Every SC_GEOM column, keyed by name.
    """

    if backplane is None:
        backplane = center_backplane(sampling)
    shape = sampling.times.shape
    name = track.name
    (position, velocity, altitude) = body_states(track, sampling)

    midtime = sampling.obs.midtime
    order = np.argsort(sampling.times, axis=None)
    distance = float(np.interp(midtime, sampling.times.ravel()[order],
                               track.distance.ravel()[order]))
    (su, sv) = np.ravel(sampling.obs.fov.uv_scale.vals)
    diameter = 2. * track.equatorial_radius / distance / min(su, sv)

    (center_y, center_z, fully_inside) = center_crossing(track, sampling, window)
    local_time = as_degrees(backplane.sub_observer_longitude(name, reference='sha',
                                                             direction='east'),
                            shape, wrap=True) / np.float32(15.)

    row: dict[str, Any] = {
        'NAME': name,
        'SUB_SC_LAT_CENTRIC': as_degrees(backplane.sub_observer_latitude(name),
                                         shape),
        'SUB_SC_LAT_GRAPHIC': as_degrees(backplane.sub_observer_latitude(
            name, lat_type='graphic'), shape),
        'SUB_SC_LON': as_degrees(backplane.sub_observer_longitude(name), shape,
                                 wrap=True),
        'SUB_SOLAR_LAT_CENTRIC': as_degrees(backplane.sub_solar_latitude(name), shape),
        'SUB_SOLAR_LAT_GRAPHIC': as_degrees(backplane.sub_solar_latitude(
            name, lat_type='graphic'), shape),
        'SUB_SOLAR_LON': as_degrees(backplane.sub_solar_longitude(name), shape,
                                    wrap=True),
        'SC_ALTITUDE': as_float(altitude, shape),
        'VEL_X_SC_RATE': as_float(velocity[..., 0], shape),
        'VEL_Y_SC_RATE': as_float(velocity[..., 1], shape),
        'VEL_Z_SC_RATE': as_float(velocity[..., 2], shape),
        'VX_SC': as_float(position[..., 0], shape),
        'VY_SC': as_float(position[..., 1], shape),
        'VZ_SC': as_float(position[..., 2], shape),
        'CENTER_RA': as_degrees(track.ra, shape, wrap=True),
        'CENTER_DEC': as_degrees(track.dec, shape),
        'CENTER_PHASE_ANGLE': as_degrees(backplane.center_phase_angle(name), shape),
        'SUB_SC_LOCAL_TIME': local_time.astype('float32'),
        'PROJECTED_DIAMETER': np.float32(diameter),
        'CENTER_Y': np.float32(center_y),
        'CENTER_Z': np.float32(center_z),
        'FULLY_INSIDE_FLAG': np.uint8(fully_inside),
    }
    return row
