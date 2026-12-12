##########################################################################################
# uvis_geometry/general_geom.py
##########################################################################################
"""GENERAL_GEOM: the backplanes that do not depend on any body.

* ``TIME_ET``: the time of every sample, float64, from :attr:`Sampling.times`.
* ``RA`` and ``DEC``: the apparent J2000 direction of every line of sight, corrected
  for stellar aberration, in degrees.
"""

import numpy as np
import oops

from ._arrays import as_degrees
from .sampling import Sampling

__all__ = ['general_geom_chunk', 'time_et']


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
