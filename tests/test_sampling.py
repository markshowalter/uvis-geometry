##########################################################################################
# tests/test_sampling.py
##########################################################################################

import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import oops
import pytest

from uvis_geometry import _subsampling
from uvis_geometry.products import load_product
from uvis_geometry.sampling import (
    DEFAULT_POLICY,
    PIXEL_POINTS,
    NTOutOfRange,
    Sampling,
    SubsamplingPolicy,
    pixel_uv,
    readout_smear,
    smear_pixels,
    time_fractions,
    time_grid,
)

LABELS = Path(__file__).parent / 'data' / 'labels'

SLIT = 0.002        # slit width, radians
ROW = 0.001         # row height, radians


def _obs(nyg: int = 8, nz: int = 4, *, frame: Any = 'J2000', tstart: float = 100.,
         tstride: float = 12., texp: float = 10.) -> Any:
    """A geometry observation built without SPICE."""
    cadence = oops.cadence.Metronome(tstart, tstride, texp, nz)
    fov = oops.fov.FlatFOV((SLIT, ROW), (1, nyg))
    return oops.observation.TimedImage(('v', 'ut'), cadence=cadence, fov=fov,
                                       path='SSB', frame=frame)


def test_vendored_policy_is_unmodified() -> None:
    text = Path(_subsampling.__file__).read_text()
    body = text.split('#' * 90 + '\n', 3)[3]    # drop the three-line banner block
    digest = hashlib.sha256(body.encode()).hexdigest()
    assert digest == ('b54c452c50ab683621a7f2ce39dd3869343525c6da504b4a986241cb8eb2fbd8')


def test_default_policy() -> None:
    assert DEFAULT_POLICY.describe() == '1px/sub, NT 3-33'
    assert [DEFAULT_POLICY.recommend(s) for s in (0., 0.6, 1., 1.3, 9.4, 142.)] == [
        3, 3, 3, 3, 11, 33]


@pytest.mark.parametrize('kwargs', [{'minimum': 2}, {'minimum': 5, 'maximum': 4},
                                    {'pixels_per_subsample': 0.}])
def test_policy_rejects(kwargs: dict[str, Any]) -> None:
    with pytest.raises(NTOutOfRange):
        SubsamplingPolicy(**kwargs)


def test_policy_rejects_bad_smear() -> None:
    for smear in (-1., float('nan'), float('inf')):
        with pytest.raises(NTOutOfRange, match='finite'):
            DEFAULT_POLICY.recommend(smear)
    assert _subsampling.smear_pixels(-0.5, 2., 0.25) == 4.
    with pytest.raises(NTOutOfRange, match='positive'):
        _subsampling.smear_pixels(1., 1., 0.)


def test_time_fractions() -> None:
    assert time_fractions(3).tolist() == [0., 0.5, 1.]
    assert time_fractions(2).tolist() == [0., 1.]
    with pytest.raises(ValueError, match='at least 2'):
        time_fractions(1)


def test_time_grid() -> None:
    cadence = oops.cadence.Metronome(100., 12., 10., 4)
    grid = time_grid(cadence, 3)
    assert grid.shape == (3, 4)
    assert grid.dtype == np.float64
    assert grid[:, 0].tolist() == [100., 105., 110.]
    assert grid[:, 3].tolist() == [136., 141., 146.]
    assert grid[1].tolist() == [105., 117., 129., 141.]


def test_time_grid_keeps_full_precision() -> None:
    cadence = oops.cadence.Metronome(414279307.7041518, 240., 240., 2)
    grid = time_grid(cadence, 3)
    assert grid[0, 0] == 414279307.7041518
    assert grid[2, 1] == 414279307.7041518 + 480.


def test_pixel_uv() -> None:
    assert PIXEL_POINTS.tolist() == [[0.5, 0.5], [1., 1.], [0., 1.], [0., 0.], [1., 0.]]
    uv = pixel_uv(3)
    assert uv.shape == (3, 5, 2)
    assert uv[0].tolist() == [[0.5, 0.5], [1., 1.], [0., 1.], [0., 0.], [1., 0.]]
    assert uv[2].tolist() == [[0.5, 2.5], [1., 3.], [0., 3.], [0., 2.], [1., 2.]]


def test_smear_of_a_fixed_pointing_is_zero() -> None:
    assert smear_pixels(_obs()) == pytest.approx(0., abs=1.e-9)


def test_smear_across_the_slit() -> None:
    # Rotating about the instrument y axis moves the line of sight across the slit:
    # 4.5 slit widths during each 10 s integration.
    rate = 4.5 * SLIT / 10.
    frame = oops.frame.SpinFrame(0., rate, 100., 'y', 'J2000')
    obs = _obs(frame=frame)
    # Exact up to the tangent projection of the flat FOV.
    assert smear_pixels(obs) == pytest.approx(4.5, rel=1.e-4)
    assert readout_smear(obs) == pytest.approx([4.5] * 4, rel=1.e-4)
    sampling = Sampling.for_observation(obs)
    assert sampling.nt == 6
    assert sampling.smear == pytest.approx(4.5, rel=1.e-4)
    assert sampling.max_smear == pytest.approx(4.5, rel=1.e-4)


def test_median_ignores_a_slew() -> None:
    # A steady drift of 0.1 slit width per second. Six readouts last 1 s and drift 0.1
    # pixel; the last two last 300 s, as if they spanned a slew, and drift 30 pixels.
    cadence = oops.cadence.Sequence([100. + 12. * n for n in range(8)],
                                    [1.] * 6 + [300.] * 2)
    frame = oops.frame.SpinFrame(0., 0.1 * SLIT, 100., 'y', 'J2000')
    fov = oops.fov.FlatFOV((SLIT, ROW), (1, 8))
    obs = oops.observation.TimedImage(('v', 'ut'), cadence=cadence, fov=fov,
                                      path='SSB', frame=frame)
    drifts = readout_smear(obs)
    assert drifts[:6] == pytest.approx([0.1] * 6, rel=1.e-3)
    assert drifts[6:] == pytest.approx([30.] * 2, rel=1.e-2)
    assert smear_pixels(obs) == pytest.approx(0.1, rel=1.e-3)
    sampling = Sampling.for_observation(obs)
    assert sampling.nt == 3
    assert sampling.smear == pytest.approx(0.1, rel=1.e-3)
    assert sampling.max_smear == pytest.approx(30., rel=1.e-2)


def test_unmeasurable_drift_is_infinite() -> None:
    # Half a turn during each 10 s integration points the line of sight backward.
    frame = oops.frame.SpinFrame(0., np.pi / 10., 100., 'y', 'J2000')
    drifts = readout_smear(_obs(frame=frame))
    assert np.all(np.isinf(drifts))


def test_smear_along_the_slit() -> None:
    # Rotating about the instrument x axis moves the line of sight along the slit.
    rate = 2.2 * ROW / 10.
    frame = oops.frame.SpinFrame(0., rate, 100., 'x', 'J2000')
    assert smear_pixels(_obs(frame=frame)) == pytest.approx(2.2, rel=1.e-4)


def test_smear_from_rotation_about_the_boresight() -> None:
    # Rotating about the boresight moves the end rows across the slit; the middle row
    # stays put. With 40 rows, the end rows are 20 rows (0.020 rad) from the center.
    angle = 0.01                                    # radians per integration
    frame = oops.frame.SpinFrame(0., angle / 10., 100., 'z', 'J2000')
    expected = 20 * ROW * angle / SLIT              # 0.1 slit widths
    assert smear_pixels(_obs(nyg=40, frame=frame)) == pytest.approx(expected, rel=1.e-3)


def test_sampling_properties() -> None:
    obs = _obs(nyg=8, nz=4)
    sampling = Sampling.for_observation(obs)
    assert sampling.nt == 3
    assert sampling.nt_rule == '1px/sub, NT 3-33'
    assert (sampling.nyg, sampling.nz) == (8, 4)
    assert sampling.dims == {'NYG': 8, 'NZ': 4, 'NT': 3}
    assert sampling.shape == (3, 4, 8, 5)
    assert sampling.times.shape == (3, 4)
    assert sampling.uv.shape == (8, 5, 2)
    assert sampling.meshgrid.shape == (8, 5)
    assert sampling.time().shape == (3, 4, 1, 1)
    assert sampling.time(slice(1, 3)).shape == (3, 2, 1, 1)


def test_sampling_with_a_given_nt() -> None:
    obs = _obs()
    assert Sampling.for_observation(obs, nt=7).nt == 7
    with pytest.raises(NTOutOfRange):
        Sampling.for_observation(obs, nt=2)
    with pytest.raises(NTOutOfRange):
        Sampling.for_observation(obs, nt=34)
    loose = SubsamplingPolicy(maximum=65)
    assert Sampling.for_observation(obs, nt=40, policy=loose).nt == 40


def test_backplane_times() -> None:
    sampling = Sampling.for_observation(_obs(nyg=8, nz=4))
    backplane: Any = sampling.backplane()
    assert backplane._time.shape == (3, 4, 1, 1)
    assert np.array_equal(backplane._time.vals[:, :, 0, 0], sampling.times)
    part: Any = sampling.backplane(slice(2, 4))
    assert part._time.shape == (3, 2, 1, 1)


def test_backplanes_that_vary_in_time() -> None:
    # A spinning frame makes RA depend on time, so the backplane has every axis.
    frame = oops.frame.SpinFrame(0., 1.e-4, 100., 'y', 'J2000')
    sampling = Sampling.for_observation(_obs(nyg=8, nz=4, frame=frame))
    ra = sampling.backplane().right_ascension()
    assert ra.shape == sampling.shape == (3, 4, 8, 5)
    part = sampling.backplane(slice(2, 4)).right_ascension()
    assert part.shape == (3, 2, 8, 5)
    assert np.allclose(part.vals, ra.vals[:, 2:4])


def test_full_restores_missing_axes() -> None:
    # With a fixed pointing, OOPS gives RA without the time axes.
    sampling = Sampling.for_observation(_obs(nyg=8, nz=4))
    ra = sampling.backplane().right_ascension()
    assert ra.shape == (8, 5)
    full = sampling.full(ra.vals)
    assert full.shape == (3, 4, 8, 5)
    assert np.array_equal(full[2, 3], ra.vals)
    assert sampling.chunk_shape(slice(1, 3)) == (3, 2, 8, 5)
    assert sampling.full(ra.vals, slice(1, 3)).shape == (3, 2, 8, 5)
    assert sampling.full(7., slice(3, None)).shape == (3, 1, 8, 5)
    with pytest.raises(ValueError):
        sampling.full(np.zeros((8, 4)))


def test_corners_span_one_pixel() -> None:
    # With a fixed pointing, the center lies midway between opposite corners.
    sampling = Sampling.for_observation(_obs(nyg=4, nz=2))
    los = sampling.obs.fov.los_from_uv(sampling.uv).unit().vals     # (4, 5, 3)
    center = los[:, 0]
    mid = 0.5 * (los[:, 1] + los[:, 3])
    assert np.allclose(center[..., :2], mid[..., :2], atol=1.e-9)


@pytest.mark.parametrize(('max_points', 'expected'), [
    (10**9, [slice(0, 7)]),
    (3 * 8 * 5 * 3, [slice(0, 3), slice(3, 6), slice(6, 7)]),
    (3 * 8 * 5 * 3 + 1, [slice(0, 3), slice(3, 6), slice(6, 7)]),
    (1, [slice(n, n + 1) for n in range(7)]),
])
def test_chunks(max_points: int, expected: list[slice]) -> None:
    sampling = Sampling.for_observation(_obs(nyg=8, nz=7))
    assert list(sampling.chunks(max_points)) == expected
    assert sampling.chunk_count(max_points) == len(expected)


@pytest.mark.parametrize('bad', [0, -5, 2.5, True])
def test_chunks_rejects(bad: Any) -> None:
    sampling = Sampling.for_observation(_obs())
    with pytest.raises(ValueError, match='positive integer'):
        list(sampling.chunks(bad))
    with pytest.raises(ValueError, match='positive integer'):
        sampling.chunk_count(bad)


##########################################################################################
# With the real host and SPICE
##########################################################################################

@pytest.mark.spice
@pytest.mark.parametrize(('name', 'nt'), [
    ('EUV2012_242_00_39', 3),       # Saturn, slow drift
    ('EUV2002_198_03_26', 3),       # 1 s integrations
    ('EUV2004_018_01_12', 11),      # 9.4 pixels of smear
    ('EUV2013_047_09_33', 3),       # only the last readout includes a slew
])
def test_sampling_with_spice(name: str, nt: int) -> None:
    (product,) = load_product(LABELS / f'{name}.LBL')
    sampling = Sampling.for_observation(product.obs)
    assert sampling.nt == nt
    assert sampling.shape == (nt, product.nz, product.window.nyg, 5)
    chunk = next(sampling.chunks())
    assert sampling.backplane(chunk).right_ascension().shape == (
        nt, chunk.stop - chunk.start, product.window.nyg, 5)
