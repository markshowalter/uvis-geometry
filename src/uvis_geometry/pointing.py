##########################################################################################
# uvis_geometry/pointing.py
##########################################################################################
"""Instrument pointing across gaps in the C-kernel coverage.

The reconstructed Cassini C kernels leave gaps in the spacecraft's attitude: a few
seconds where one kernel file ends and the next begins, and sometimes longer. SPICE
cannot evaluate the instrument frame inside a gap, and OOPS evaluates it on a grid that
extends several seconds beyond the times it is asked for. So a product whose time span
comes near a gap would fail.

For such a product, :func:`bridged_frame` returns a :class:`BridgedFrame` in place of
the host's SPICE frame. Where the C kernels cover a time, it returns the SPICE pointing
exactly. Elsewhere:

* across a gap of at most :data:`MAX_BRIDGED_GAP` seconds, it interpolates with a
  smooth rotation spline fitted to the SPICE pointing on both sides of the gap;
* inside a longer gap, and before the first or after the last covered time, the
  transform is masked, so every value computed from it is NaN (or null for flags).

A product whose span, with a margin, is wholly covered keeps the host's frame.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import cspyce
import numpy as np
import oops
from scipy.interpolate import CubicSpline
from scipy.spatial.transform import Rotation, RotationSpline

__all__ = [
    'BRIDGE_CONTEXT',
    'COVERAGE_MARGIN',
    'MAX_BRIDGED_GAP',
    'SAMPLE_STEP',
    'BridgedFrame',
    'bridged_frame',
    'ck_coverage',
    'coverage_gaps',
    'merge_intervals',
    'spice_sampler',
]

#: The longest gap in the C-kernel coverage, in seconds, that is bridged by
#: interpolation; inside a longer gap the pointing is undefined.
MAX_BRIDGED_GAP = 10.

#: The spacing, in seconds, of the pointing samples that a bridging spline is fitted
#: to.
SAMPLE_STEP = 1.

#: The span, in seconds, on each side of a short gap whose pointing samples the bridging
#: spline is fitted to.
BRIDGE_CONTEXT = 5.

#: The margin, in seconds, added to each end of a product's time span when checking its
#: coverage. It exceeds the padding of OOPS's frame interpolation grid (5 s plus four
#: 1-s steps) at each end.
COVERAGE_MARGIN = 20.

#: A function that returns the rotation matrices from J2000 to the instrument frame,
#: shape ``(N, 3, 3)``, and the angular velocities, shape ``(N, 3)``, at N times.
Sampler = Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]


def merge_intervals(intervals: Any) -> np.ndarray:
    """Merge overlapping or touching intervals.

    Parameters:
        intervals: Pairs ``(start, end)``, in any order; an array of shape ``(N, 2)``.

    Returns:
        The union as sorted, disjoint intervals, shape ``(M, 2)``.
    """

    intervals = np.asarray(intervals, dtype=float).reshape(-1, 2)
    merged: list[list[float]] = []
    for (start, end) in intervals[np.argsort(intervals[:, 0], kind='stable')]:
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return np.array(merged, dtype=float).reshape(-1, 2)


def coverage_gaps(coverage: Any, tmin: float, tmax: float) -> np.ndarray:
    """The parts of a time span that are not covered.

    Parameters:
        coverage: The covered intervals, as :func:`merge_intervals` returns them.
        tmin: The start of the span.
        tmax: The end of the span.

    Returns:
        The uncovered intervals within ``[tmin, tmax]``, shape ``(N, 2)``. Their ends
        are open: an interval's end points are covered, or are the ends of the span.
    """

    gaps = []
    start = tmin
    for (a, b) in merge_intervals(coverage):
        if b < start:
            continue
        if a > tmax:
            break
        if a > start:
            gaps.append((start, a))
        start = max(start, b)
    if start < tmax:
        gaps.append((start, tmax))
    return np.array(gaps, dtype=float).reshape(-1, 2)


def ck_coverage(ck_id: int) -> np.ndarray:
    """The times covered, with angular velocity, by the loaded C kernels of one object.

    Parameters:
        ck_id: The C-kernel object ID, such as -82000 for the Cassini spacecraft.

    Returns:
        The covered intervals in seconds TDB, as :func:`merge_intervals` returns them.
    """

    intervals = [np.asarray(cspyce.ckcov(cspyce.kdata(k, 'CK')[0], ck_id, True,
                                         'INTERVAL', 0., 'TDB')).reshape(-1, 2)
                 for k in range(cspyce.ktotal('CK'))]
    return merge_intervals(np.concatenate(intervals) if intervals else [])


class BridgedFrame(oops.Frame):
    """An instrument frame that bridges short gaps in the C-kernel coverage.

    The frame is defined relative to J2000. Where the C kernels cover a time, the
    pointing is the SPICE value itself, evaluated once per distinct time and cached
    (the frame depends only on time, so a backplane needs it at only NT x NZ times).
    Inside a gap of at most `max_gap` seconds, it comes from a rotation spline fitted
    to samples every `step` seconds within :data:`BRIDGE_CONTEXT` seconds of the gap
    on each side; the spline meets the SPICE values at both ends of the gap. Inside a
    longer gap, and outside the span, the transform is masked.
    """

    def __init__(self, sampler: Sampler, coverage: Any, tmin: float, tmax: float, *,
                 origin: Any = None, max_gap: float = MAX_BRIDGED_GAP,
                 step: float = SAMPLE_STEP, name: str = '') -> None:
        """Find the gaps and fit a spline across each short one.

        Parameters:
            sampler: The function that evaluates the pointing at covered times.
            coverage: The covered intervals.
            tmin: The start of the span in which the frame is defined.
            tmax: The end of that span.
            origin: The frame's origin path, as for the SPICE frame it replaces.
            max_gap: The longest gap, in seconds, to bridge.
            step: The spacing, in seconds, of the samples a bridging spline is fitted
                to.
            name: The name of the frame it replaces, for :meth:`show`.
        """

        self._sampler = sampler
        self._covered = np.array([(max(a, tmin), min(b, tmax))
                                  for (a, b) in merge_intervals(coverage)
                                  if b >= tmin and a <= tmax]).reshape(-1, 2)
        gaps = coverage_gaps(self._covered, tmin, tmax)
        # A gap at either end of the span has SPICE values on one side only.
        short = ((gaps[:, 1] - gaps[:, 0] <= max_gap) & (gaps[:, 0] > tmin)
                 & (gaps[:, 1] < tmax))
        self._long_gaps = gaps[~short]
        self._bridges = [(a, b) + self._bridge(a, b, step) for (a, b) in gaps[short]]
        self._cache: dict[float, tuple[np.ndarray, np.ndarray]] = {}
        self._name = name

        self._reference = oops.Frame.J2000
        self._origin = origin
        self._shape = ()
        self._register(None)                            # type: ignore[attr-defined]

    def _bridge(self, a: float, b: float, step: float,
                ) -> tuple[RotationSpline, CubicSpline]:
        """The splines of rotation and angular velocity across the gap ``(a, b)``."""

        before = np.append(np.arange(a - BRIDGE_CONTEXT, a, step), a)
        after = np.append(b, np.arange(b + step, b + BRIDGE_CONTEXT + step / 2., step))
        knots = np.concatenate([before, after])
        knots = knots[self._is_covered(knots)]
        (matrices, omegas) = self._sampler(knots)
        return (RotationSpline(knots, Rotation.from_matrix(matrices)),
                CubicSpline(knots, omegas, axis=0))

    def _is_covered(self, time: np.ndarray) -> np.ndarray:
        """True where a time lies in a covered interval."""

        covered = np.zeros(np.shape(time), dtype=bool)
        for (a, b) in self._covered:
            covered |= (time >= a) & (time <= b)
        return covered

    @property
    def long_gaps(self) -> np.ndarray:
        """The gaps in which the pointing is masked, shape ``(N, 2)``."""

        return self._long_gaps

    @property
    def bridged_gaps(self) -> np.ndarray:
        """The gaps across which the pointing is interpolated, shape ``(N, 2)``."""

        return np.array([bridge[:2] for bridge in self._bridges]).reshape(-1, 2)

    def masked_times(self, time: Any) -> np.ndarray:
        """True where the pointing at a time is undefined.

        Parameters:
            time: The times, an array of any shape.

        Returns:
            A boolean array of the same shape.
        """

        time = np.asarray(time, dtype=float)
        bridged = np.zeros(time.shape, dtype=bool)
        for (a, b, _, _) in self._bridges:
            bridged |= (time > a) & (time < b)
        return ~(self._is_covered(time) | bridged)

    def transform_at_time(self, time: Any, *, quick: Any = None) -> oops.Transform:
        """The transform from J2000 to this frame.

        Parameters:
            time: The times in seconds TDB.
            quick: Ignored.

        Returns:
            The transform, masked where the pointing is undefined.
        """

        time = oops.Scalar.as_scalar(time).as_float()
        values = np.asarray(time.vals, dtype=float)
        mask = self.masked_times(values) | np.asarray(time.mask, dtype=bool)
        (unique, inverse) = np.unique(np.where(mask, np.nan, values),
                                      return_inverse=True)
        valid = np.isfinite(unique)
        (matrices, omegas) = self._evaluate(unique[valid])
        matrix = np.zeros((len(unique), 3, 3))
        omega = np.zeros((len(unique), 3))
        matrix[valid] = matrices
        omega[valid] = omegas
        matrix[~valid] = np.eye(3)
        shape = values.shape
        inverse = inverse.reshape(shape)
        return oops.Transform(oops.Matrix3(matrix[inverse], mask=mask if mask.any()
                                           else False),
                              oops.Vector3(omega[inverse], mask=mask if mask.any()
                                           else False),
                              self._wayframe,               # type: ignore[attr-defined]
                              self._reference)

    def _evaluate(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The matrices and angular velocities at times where the pointing is defined."""

        matrices = np.empty((len(times), 3, 3))
        omegas = np.empty((len(times), 3))
        bridged = np.zeros(len(times), dtype=bool)
        for (a, b, rotation, omega) in self._bridges:
            inside = (times > a) & (times < b)
            if inside.any():
                matrices[inside] = rotation(times[inside]).as_matrix()
                omegas[inside] = omega(times[inside])
                bridged |= inside

        missing = [t for t in times[~bridged] if t not in self._cache]
        if missing:
            (new_matrices, new_omegas) = self._sampler(np.array(missing))
            for (k, t) in enumerate(missing):
                self._cache[t] = (new_matrices[k], new_omegas[k])
        for i in np.flatnonzero(~bridged):
            (matrices[i], omegas[i]) = self._cache[times[i]]
        return (matrices, omegas)

    def _show(self, level: int, indent: int = 0) -> str:
        return f'BridgedFrame("{self._name}")'


def spice_sampler(frame_name: str) -> Sampler:
    """A :data:`Sampler` that evaluates a SPICE frame relative to J2000.

    Parameters:
        frame_name: The SPICE frame, such as ``'CASSINI_UVIS_EUV'``.

    Returns:
        The sampler.
    """

    def sample(times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        matrices = np.empty((len(times), 3, 3))
        omegas = np.empty((len(times), 3))
        for (k, t) in enumerate(times):
            (matrices[k], omegas[k]) = cspyce.xf2rav(cspyce.sxform('J2000', frame_name,
                                                                   t))
        return (matrices, omegas)

    return sample


def bridged_frame(host_obs: Any, *, max_gap: float = MAX_BRIDGED_GAP) -> Any:
    """The frame to compute a host observation's geometry with.

    Parameters:
        host_obs: The host's observation, with the subfields ``spice_frame_name`` and
            ``ck_object_id``.
        max_gap: The longest gap, in seconds, to bridge.

    Returns:
        The host's frame if the C kernels cover the observation's time span with a margin
        of :data:`COVERAGE_MARGIN` seconds; otherwise a :class:`BridgedFrame`.

    Raises:
        ValueError: If the C kernels cover fewer than two of the times to sample.
    """

    (tmin, tmax) = (float(t) for t in host_obs.cadence.time)
    (tmin, tmax) = (tmin - COVERAGE_MARGIN, tmax + COVERAGE_MARGIN)
    coverage = ck_coverage(int(host_obs.subfields['ck_object_id']))
    if not len(coverage_gaps(coverage, tmin, tmax)):
        return host_obs.frame
    name = host_obs.subfields['spice_frame_name']
    return BridgedFrame(spice_sampler(name), coverage, tmin, tmax,
                        origin=host_obs.frame.origin, max_gap=max_gap, name=name)
