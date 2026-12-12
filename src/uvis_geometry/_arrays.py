##########################################################################################
# uvis_geometry/_arrays.py
##########################################################################################
"""Conversions from OOPS results to the arrays stored in the geometry tables.

OOPS returns masked :class:`polymath.Scalar` objects, in radians for angles, and leaves
out the axes along which a result does not vary. The tables store float32 with NaN
where a value is undefined, and flags as uint8 0/1 with :data:`~uvis_geometry.schema.
FLAG_NULL` where a flag is undefined, always at the full shape.
"""

import contextlib
from typing import Any

import numpy as np

from .schema import FLAG_NULL


def _vals_and_mask(value: Any, shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """The values and mask of a Scalar, a NumPy array or a number, at `shape`."""

    if hasattr(value, 'vals'):
        vals = np.asarray(value.vals, dtype='float64')
        mask = np.asarray(value.mask, dtype=bool)
    else:
        vals = np.asarray(value, dtype='float64')
        mask = np.zeros((), dtype=bool)
    return (np.broadcast_to(vals, shape), np.broadcast_to(mask, shape))


def as_float(value: Any, shape: tuple[int, ...], *, scale: float = 1.,
             dtype: str = 'float32') -> np.ndarray:
    """An array of the values, with NaN where they are masked or not finite.

    Parameters:
        value: A Scalar, an array or a number that broadcasts to `shape`.
        shape: The shape of the result.
        scale: A factor to apply to the values.
        dtype: The type of the result.

    Returns:
        A new array of the given shape and type.
    """

    (vals, mask) = _vals_and_mask(value, shape)
    result = np.where(mask, np.nan, vals * scale)
    return result.astype(dtype)


def as_degrees(value: Any, shape: tuple[int, ...], *, wrap: bool = False) -> np.ndarray:
    """An array of angles in degrees, float32, with NaN where they are masked.

    Parameters:
        value: Angles in radians, as for :func:`as_float`.
        shape: The shape of the result.
        wrap: True to reduce the angles to the range 0 to 360 (exclusive).

    Returns:
        A new float32 array.
    """

    degrees = as_float(value, shape, scale=180. / np.pi, dtype='float64')
    if wrap:
        degrees %= 360.
        degrees[degrees >= 360.] = 0.       # values that round up to 360 in float32
    result = degrees.astype('float32')
    if wrap:
        result[result >= 360.] = 0.
    return result


def as_flag(value: Any, defined: Any, shape: tuple[int, ...]) -> np.ndarray:
    """An array of 0/1 flags, uint8, with FLAG_NULL where the flag is undefined.

    Parameters:
        value: True where the flag is set: a Boolean (or Boolean-valued Scalar) array
            that broadcasts to `shape`. Masked values count as False.
        defined: True where the flag is defined, as for `value`; masked counts as
            False.
        shape: The shape of the result.

    Returns:
        A new uint8 array.
    """

    (vals, mask) = _vals_and_mask(value, shape)
    (dvals, dmask) = _vals_and_mask(defined, shape)
    flags = np.where((vals != 0) & ~mask, 1, 0).astype('uint8')
    flags[(dvals == 0) | dmask] = FLAG_NULL
    return flags


def masked_arithmetic() -> contextlib.AbstractContextManager[Any]:
    """A context that silences NumPy's divide and invalid-value warnings.

    Where a line of sight does not meet a ring plane, OOPS leaves a placeholder
    intercept at radius 0 under the mask and still evaluates the orbital velocity of the
    ring there, dividing by the radius. The results are masked and discarded, so the
    warnings mean nothing; this is used around every computation that intercepts a ring.
    """

    return np.errstate(divide='ignore', invalid='ignore')


def unmasked(value: Any, shape: tuple[int, ...]) -> np.ndarray:
    """A Boolean array, True where a Scalar is not masked.

    Parameters:
        value: A Scalar, an array or a number.
        shape: The shape of the result.

    Returns:
        A new Boolean array.
    """

    return ~_vals_and_mask(value, shape)[1].copy()
