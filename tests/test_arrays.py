##########################################################################################
# tests/test_arrays.py
##########################################################################################

import numpy as np
import oops
import pytest

from uvis_geometry._arrays import as_degrees, as_flag, as_float, unmasked
from uvis_geometry.schema import FLAG_NULL


def test_as_float() -> None:
    value = oops.Scalar([1., 2., 3.], mask=[False, True, False])
    result = as_float(value, (2, 3), scale=2.)
    assert result.dtype == np.float32
    assert result.shape == (2, 3)
    assert np.array_equal(result[1], [2., np.nan, 6.], equal_nan=True)
    assert as_float(5., (2,)).tolist() == [5., 5.]
    assert as_float(np.array([1., np.inf]), (2,), dtype='float64').dtype == np.float64


def test_as_degrees() -> None:
    value = oops.Scalar([0., np.pi / 2., -np.pi / 2., 2. * np.pi - 1.e-12])
    assert as_degrees(value, (4,)).tolist() == pytest.approx([0., 90., -90., 360.])
    wrapped = as_degrees(value, (4,), wrap=True)
    assert wrapped.tolist() == pytest.approx([0., 90., 270., 0.])
    assert np.all(wrapped < 360.)
    masked = oops.Scalar([1., 2.], mask=[True, False])
    assert np.isnan(as_degrees(masked, (2,))[0])


def test_as_flag() -> None:
    value = oops.Boolean([True, False, True, True], mask=[False, False, True, False])
    defined = np.array([True, True, True, False])
    assert as_flag(value, defined, (4,)).tolist() == [1, 0, 0, FLAG_NULL]
    assert as_flag(value, True, (4,)).dtype == np.uint8
    masked_defined = oops.Boolean([True, True], mask=[True, False])
    assert as_flag(np.array([1, 1]), masked_defined, (2,)).tolist() == [FLAG_NULL, 1]


def test_unmasked() -> None:
    value = oops.Scalar([1., 2.], mask=[True, False])
    assert unmasked(value, (3, 2)).tolist() == [[False, True]] * 3
    assert unmasked(np.zeros(2), (2,)).tolist() == [True, True]
