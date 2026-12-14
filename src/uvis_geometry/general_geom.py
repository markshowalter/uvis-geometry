##########################################################################################
# uvis_geometry/general_geom.py
##########################################################################################
"""GENERAL_GEOM: the backplanes that do not depend on any body.

* ``TIME_ET``: the time of every sample, float64, from :attr:`Sampling.times`.
* ``RA`` and ``DEC``: the apparent J2000 direction of every line of sight, corrected
  for stellar aberration, in degrees.

It also derives SLITANGL, the primary header's single slit angle, from RA and DEC
(:func:`slit_angle`).
"""

import numpy as np
import oops

from ._arrays import as_degrees
from .sampling import Sampling

__all__ = ['general_geom_chunk', 'slit_angle', 'time_et']


def time_et(sampling: Sampling) -> np.ndarray:
    """The TIME_ET column.

    Parameters:
        sampling: The sampling of the window.

    Returns:
        A float64 array of shape ``(NT, NZ)``, seconds TDB.
    """

    return np.array(sampling.times, dtype='float64')


def general_geom_chunk(backplane: oops.Backplane, sampling: Sampling,
                       zslice: slice) -> dict[str, np.ndarray]:
    """The RA and DEC columns for some of the readouts.

    Parameters:
        backplane: The Backplane of the readouts, from :meth:`Sampling.backplane`.
        sampling: The sampling of the window.
        zslice: The readouts that `backplane` covers.

    Returns:
        The RA and DEC arrays, float32 degrees, each of shape ``(NT, nz, NYG, 5)``.
    """

    shape = sampling.chunk_shape(zslice)
    return {
        'RA': as_degrees(backplane.right_ascension(), shape, wrap=True),
        'DEC': as_degrees(backplane.declination(), shape),
    }


def _unit_vectors(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """J2000 unit vectors, shape (..., 3), from RA and DEC in degrees."""

    (ra, dec) = (np.radians(np.asarray(ra, dtype='float64')),
                 np.radians(np.asarray(dec, dtype='float64')))
    return np.stack([np.cos(dec) * np.cos(ra), np.cos(dec) * np.sin(ra), np.sin(dec)],
                    axis=-1)


def slit_angle(ra: np.ndarray, dec: np.ndarray) -> float | None:
    """The position angle on the sky of the slit, for the SLITANGL header keyword.

    This is the direction of increasing detector row (+Y), measured from celestial
    north through east, in degrees from 0 to 360. It goes from the middle of the first
    row's low edge to the middle of the last row's high edge, at the middle time
    sample of the readout nearest the middle of the observation whose pointing is
    defined.

    Parameters:
        ra: The RA column of GENERAL_GEOM, shape ``(NT, NZ, NYG, 5)``, degrees; the
            points along the last axis are in the order of
            :data:`~uvis_geometry.sampling.PIXEL_POINTS`.
        dec: The DEC column, with the same shape.

    Returns:
        The angle, or None if no readout's pointing is defined.
    """

    (nt, nz) = ra.shape[:2]
    vectors = _unit_vectors(ra[nt // 2], dec[nt // 2])         # (NZ, NYG, 5, 3)

    # Points 3 and 4 are (u,v) = (0,0) and (1,0): the low edge of a row. Points 1 and
    # 2, (1,1) and (0,1), are its high edge.
    start = vectors[:, 0, 3] + vectors[:, 0, 4]
    end = vectors[:, -1, 1] + vectors[:, -1, 2]
    defined = np.flatnonzero(np.isfinite(start).all(axis=-1)
                             & np.isfinite(end).all(axis=-1))
    if defined.size == 0:
        return None
    k = defined[np.argmin(np.abs(defined - (nz - 1) / 2.))]
    (start, end) = (start[k] / np.linalg.norm(start[k]), end[k] / np.linalg.norm(end[k]))

    # Project the direction onto the north and east unit vectors at the start point.
    east = np.cross([0., 0., 1.], start)
    north = np.cross(start, east)
    step = end - start
    angle = float(np.degrees(np.arctan2(step @ east, step @ north))) % 360.
    return 0. if angle >= 360. else angle       # a tiny negative angle gives 360.
