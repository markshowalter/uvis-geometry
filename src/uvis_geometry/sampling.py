##########################################################################################
# uvis_geometry/sampling.py
##########################################################################################
"""Where and when the geometry of one window is sampled.

Every backplane of the layout memo has the FITS shape ``(5, NYG, NZ, NT)``, which is the
NumPy shape ``(NT, NZ, NYG, 5)``:

* **5 points per pixel:** the center of the pixel and its four corners, in the order
  given by :data:`PIXEL_POINTS`.
* **NYG rows:** every unbinned detector row of the window.
* **NZ readouts:** one per integration of the cadence.
* **NT times per readout:** evenly spaced from the start to the end of each
  integration, so ``k = 0`` is the start, ``k = NT - 1`` the end, and for odd NT the
  middle sample is the midtime.

NT comes from cubegenpy's :class:`SubsamplingPolicy` with its default settings: sample
points at most one pixel apart along the smear track, at least 3 and at most 33. The
smear it is given is the median over the readouts of the pointing drift during each
integration, measured from SPICE pointing by :func:`readout_smear`. Readouts that drift
more than that, such as those that include a slew, are sampled more coarsely than the
rule asks; :attr:`Sampling.max_smear` records the worst of them.

A :class:`Sampling` holds the meshgrid and the time array that, passed to
:class:`oops.Backplane`, produce backplanes of exactly that NumPy shape. Long products
are processed in chunks of readouts (:meth:`Sampling.chunks`) to bound memory.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import oops

from ._subsampling import NTOutOfRange, SubsamplingPolicy

__all__ = [
    'DEFAULT_POLICY',
    'MAX_POINTS_PER_CHUNK',
    'PIXEL_POINTS',
    'NTOutOfRange',
    'Sampling',
    'SubsamplingPolicy',
    'pixel_uv',
    'readout_smear',
    'smear_pixels',
    'smear_statistics',
    'time_fractions',
    'time_grid',
]

#: The NT policy: cubegenpy's default rule.
DEFAULT_POLICY = SubsamplingPolicy()

#: The (u, v) offsets within a pixel of the five sample points: the center, then the
#: four corners in order around the pixel, starting at the upper u and upper v. This is
#: Geometer's order, kept for continuity with the existing UVIS geometry files. u runs
#: across the slit (0 to 1, the slit width); v runs along the slit, one unit per
#: detector row.
PIXEL_POINTS = np.array([
    (0.5, 0.5),     # center
    (1.0, 1.0),     # corner at the upper u and upper v
    (0.0, 1.0),     # corner at the lower u and upper v
    (0.0, 0.0),     # corner at the lower u and lower v
    (1.0, 0.0),     # corner at the upper u and lower v
])

#: The default largest number of sample points (NT x NZ x NYG x 5) in one chunk.
MAX_POINTS_PER_CHUNK = 2_000_000

# oops's type stubs don't declare the attributes that every Observation, Cadence and FOV
# has, so they are typed as Any here.
_Observation = Any


def time_fractions(nt: int) -> np.ndarray:
    """The fractions of an integration at which the NT time samples fall.

    Parameters:
        nt: The number of time samples per integration, at least 2.

    Returns:
        ``nt`` evenly spaced values from 0 (the start) to 1 (the end).

    Raises:
        ValueError: If `nt` is less than 2.
    """

    if nt < 2:
        raise ValueError(f'nt must be at least 2, got {nt}')
    return np.linspace(0., 1., nt)


def time_grid(cadence: Any, nt: int) -> np.ndarray:
    """The ephemeris time of every time sample, TIME_ET.

    Parameters:
        cadence: The 1-D cadence of the observation.
        nt: The number of time samples per integration.

    Returns:
        A float64 array of shape ``(NT, NZ)``, in seconds TDB (which is SPICE ET). This
        is the NumPy shape of a FITS cell with TDIM ``(NZ,NT)``.
    """

    nz = int(cadence.shape[0])
    (tstart, tstop) = cadence.time_range_at_tstep(np.arange(nz))
    tstart = np.asarray(tstart.vals, dtype='float64').reshape(nz)
    tstop = np.asarray(tstop.vals, dtype='float64').reshape(nz)
    fractions = time_fractions(nt)[:, np.newaxis]
    return tstart + fractions * (tstop - tstart)


def pixel_uv(nyg: int) -> np.ndarray:
    """The FOV coordinates of the five sample points of every row.

    Parameters:
        nyg: The number of detector rows in the window.

    Returns:
        A float64 array of shape ``(NYG, 5, 2)`` holding (u, v): u in units of the slit
        width (0 to 1), v in units of rows, with row j spanning ``j <= v <= j + 1``.
    """

    uv = np.empty((nyg, len(PIXEL_POINTS), 2))
    uv[..., 0] = PIXEL_POINTS[:, 0]
    uv[..., 1] = np.arange(nyg)[:, np.newaxis] + PIXEL_POINTS[:, 1]
    return uv


def readout_smear(obs: _Observation) -> np.ndarray:
    """The pointing drift during each integration, in detector pixels.

    For each readout, the lines of sight of the window's first row, middle and last row
    (at mid-slit) are taken at the start of the integration and located again in the
    FOV at its end. The drift of each is measured separately across the slit (in slit
    widths) and along it (in rows); the smear of the readout is the largest of these
    six values. Rotation about the boresight is caught by the two end rows.

    Parameters:
        obs: The geometry observation of the window, whose FOV has one pixel per row.

    Returns:
        A float64 array of shape ``(NZ,)``, zero or more. A drift that cannot be
        measured, because a line of sight turned 90 degrees or more from the boresight
        and so cannot be projected back into the FOV, is infinite. A readout whose
        pointing is undefined at its start or end (inside a long gap in the C kernels;
        see :mod:`~uvis_geometry.pointing`) is NaN.
    """

    fov = obs.fov
    nyg = int(np.ravel(fov.uv_shape.vals)[1])
    uv0 = oops.Pair([(0.5, 0.), (0.5, nyg / 2.), (0.5, float(nyg))])

    times = time_grid(obs.cadence, 2)                     # (2, NZ): start and end
    xform0 = obs.frame.transform_at_time(oops.Scalar(times[0][:, np.newaxis]))
    xform1 = obs.frame.transform_at_time(oops.Scalar(times[1][:, np.newaxis]))

    nz = len(times[0])
    los = fov.los_from_uv(uv0)                            # instrument frame at start
    los1 = xform1.rotate(xform0.unrotate(los))            # the same direction at the end
    uv1 = fov.uv_from_los(los1)                           # where it is in the FOV
    drift = np.abs(np.asarray(uv1.vals) - np.asarray(uv0.vals))
    drift = np.broadcast_to(drift, (nz, 3, 2)).reshape(nz, 6).max(axis=1)

    # The FOV looks along +z; a direction that has turned to z <= 0 cannot be projected.
    behind = np.broadcast_to(np.asarray(los1.vals)[..., 2] <= 0., (nz, 3)).any(axis=1)
    drift = np.where(behind | ~np.isfinite(drift), np.inf, drift)
    undefined = np.asarray(xform0.matrix.mask) | np.asarray(xform1.matrix.mask)
    undefined = np.broadcast_to(undefined, (nz, 1)).any(axis=1)
    return np.where(undefined, np.nan, drift)


def smear_statistics(drifts: np.ndarray) -> tuple[float, float]:
    """The median and largest of the readout drifts, ignoring the undefined ones.

    Parameters:
        drifts: The drifts, as :func:`readout_smear` returns them.

    Returns:
        ``(median, maximum)``; both 0 if no drift is defined.
    """

    defined = drifts[~np.isnan(drifts)]
    if not len(defined):
        return (0., 0.)
    return (float(np.median(defined)), float(defined.max()))


def smear_pixels(obs: _Observation) -> float:
    """The median over the readouts of the pointing drift during each integration.

    This is the smear given to the NT policy. The median, unlike the maximum, is not
    raised by a few readouts that include a slew.

    Parameters:
        obs: The geometry observation of the window, whose FOV has one pixel per row.

    Returns:
        The smear in detector pixels, zero or more; infinite only if more than half of
        the readouts drift too far to measure. Readouts whose pointing is undefined
        are ignored.
    """

    return smear_statistics(readout_smear(obs))[0]


def _check_positive(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f'{name} must be a positive integer, got {value!r}')


@dataclass(frozen=True)
class Sampling:
    """The sample points and times of one window.

    Build one with :meth:`for_observation`.

    Attributes:
        obs: The geometry observation of the window.
        nt: The number of time samples per integration (NT).
        smear: The smear in pixels from which NT was chosen: the median over the
            readouts of :func:`readout_smear`.
        max_smear: The largest smear of any readout, in pixels. Where it exceeds
            :attr:`smear`, those readouts are sampled more coarsely than the NT rule
            asks.
        nt_rule: The policy's one-line description, for the NT_RULE header keyword.
        times: TIME_ET, shape ``(NT, NZ)``.
        uv: The FOV coordinates of the sample points, shape ``(NYG, 5, 2)``.
    """

    obs: _Observation
    nt: int
    smear: float
    max_smear: float
    nt_rule: str
    times: np.ndarray = field(repr=False)
    uv: np.ndarray = field(repr=False)

    @staticmethod
    def for_observation(obs: _Observation, *, nt: int | None = None,
                        policy: SubsamplingPolicy = DEFAULT_POLICY) -> Sampling:
        """The sampling of a geometry observation.

        Parameters:
            obs: The geometry observation of the window.
            nt: The number of time samples per integration; None to choose it from the
                smear with `policy`. A value given here is still checked against the
                policy's limits.
            policy: The NT policy.

        Returns:
            The sampling.

        Raises:
            NTOutOfRange: If `nt` is outside the policy's limits.
        """

        (smear, max_smear) = smear_statistics(readout_smear(obs))
        nt = policy.recommend(smear) if nt is None else policy.validate(nt)
        nyg = int(np.ravel(obs.fov.uv_shape.vals)[1])
        return Sampling(obs, nt, smear, max_smear, policy.describe(),
                        time_grid(obs.cadence, nt), pixel_uv(nyg))

    @property
    def nz(self) -> int:
        """The number of readouts (NZ)."""

        return int(self.times.shape[1])

    @property
    def nyg(self) -> int:
        """The number of detector rows in the window (NYG)."""

        return int(self.uv.shape[0])

    @property
    def dims(self) -> dict[str, int]:
        """The dimension sizes, for the methods of :class:`uvis_geometry.schema.Column`.
        """

        return {'NYG': self.nyg, 'NZ': self.nz, 'NT': self.nt}

    @property
    def shape(self) -> tuple[int, int, int, int]:
        """The NumPy shape of a backplane, ``(NT, NZ, NYG, 5)``."""

        return (self.nt, self.nz, self.nyg, len(PIXEL_POINTS))

    @property
    def meshgrid(self) -> oops.Meshgrid:
        """The meshgrid of the sample points, shape ``(NYG, 5)``."""

        return oops.Meshgrid(self.obs.fov, self.uv)

    def time(self, zslice: slice = slice(None)) -> oops.Scalar:
        """The times of the samples, shaped to broadcast with :attr:`meshgrid`.

        Parameters:
            zslice: The readouts to include; all of them by default.

        Returns:
            A Scalar of shape ``(NT, nz, 1, 1)``, where nz is the number of readouts in
            `zslice`.
        """

        return oops.Scalar(self.times[:, zslice, np.newaxis, np.newaxis])

    def backplane(self, zslice: slice = slice(None)) -> oops.Backplane:
        """A Backplane for some or all of the readouts.

        Parameters:
            zslice: The readouts to include; all of them by default.

        Returns:
            A Backplane whose arrays have shape ``(NT, nz, NYG, 5)``.
        """

        return oops.Backplane(self.obs, self.meshgrid, self.time(zslice))

    def chunk_shape(self, zslice: slice = slice(None)) -> tuple[int, int, int, int]:
        """The NumPy shape of a backplane for some or all of the readouts.

        Parameters:
            zslice: The readouts to include; all of them by default.

        Returns:
            ``(NT, nz, NYG, 5)``, where nz is the number of readouts in `zslice`.
        """

        nz = len(range(*zslice.indices(self.nz)))
        return (self.nt, nz, self.nyg, len(PIXEL_POINTS))

    def full(self, values: Any, zslice: slice = slice(None)) -> np.ndarray:
        """An array broadcast to the full backplane shape of some or all readouts.

        OOPS leaves out the axes along which a backplane does not vary; for example,
        a quantity that does not depend on time comes back with shape ``(NYG, 5)``. This
        restores the full shape.

        Parameters:
            values: The array, or anything that broadcasts to the shape.
            zslice: The readouts that the array covers; all of them by default.

        Returns:
            A read-only view of shape ``(NT, nz, NYG, 5)``.

        Raises:
            ValueError: If `values` does not broadcast to that shape.
        """

        return np.broadcast_to(np.asarray(values), self.chunk_shape(zslice))

    def chunks(self, max_points: int = MAX_POINTS_PER_CHUNK) -> Iterator[slice]:
        """Split the readouts into consecutive slices of bounded size.

        Parameters:
            max_points: The largest number of sample points (NT x nz x NYG x 5) in one
                chunk; at least one readout is always included.

        Yields:
            Slices along the readout axis that together cover every readout once, in
            order.

        Raises:
            ValueError: If `max_points` is not a positive integer.
        """

        _check_positive('max_points', max_points)
        per_readout = self.nt * self.nyg * len(PIXEL_POINTS)
        step = max(1, max_points // per_readout)
        for start in range(0, self.nz, step):
            yield slice(start, min(start + step, self.nz))

    def chunk_count(self, max_points: int = MAX_POINTS_PER_CHUNK) -> int:
        """The number of slices that :meth:`chunks` yields.

        Parameters:
            max_points: As for :meth:`chunks`.

        Returns:
            The number of chunks.
        """

        _check_positive('max_points', max_points)
        per_readout = self.nt * self.nyg * len(PIXEL_POINTS)
        return math.ceil(self.nz / max(1, max_points // per_readout))
