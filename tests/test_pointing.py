##########################################################################################
# tests/test_pointing.py
##########################################################################################

from pathlib import Path
from typing import Any

import numpy as np
import oops
import pytest

import tests.toy_system as toy
from uvis_geometry.geometry import compute_geometry
from uvis_geometry.pointing import (
    MAX_BRIDGED_GAP,
    BridgedFrame,
    bridged_frame,
    ck_coverage,
    coverage_gaps,
    merge_intervals,
    spice_sampler,
)
from uvis_geometry.sampling import readout_smear, smear_statistics

LABELS = Path(__file__).parent / 'data' / 'labels'

#: The spin rate of the analytic pointing, radians per second.
RATE = 1.e-3


def _rz(angle: np.ndarray) -> np.ndarray:
    """Rotation matrices from J2000 into a frame turned by `angle` about z."""

    (c, s) = (np.cos(angle), np.sin(angle))
    matrices = np.zeros(np.shape(angle) + (3, 3))
    matrices[..., 0, 0] = c
    matrices[..., 0, 1] = s
    matrices[..., 1, 0] = -s
    matrices[..., 1, 1] = c
    matrices[..., 2, 2] = 1.
    return matrices


class _Spinner:
    """Pointing that spins uniformly about z, defined only where it is covered."""

    def __init__(self, coverage: list[tuple[float, float]]) -> None:
        self.coverage = coverage
        self.calls: list[np.ndarray] = []

    def __call__(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.calls.append(times)
        for t in times:
            assert any(a <= t <= b for (a, b) in self.coverage), f'{t} is not covered'
        omegas = np.zeros((len(times), 3))
        omegas[:, 2] = RATE
        return (_rz(RATE * times), omegas)


#: Covered intervals: a 4-s gap at (100, 104), a 26-s gap at (200, 226), and an
#: uncovered end after 295, inside the span (0, 300).
COVERAGE = [(-50., 100.), (104., 200.), (226., 295.)]


def _frame(**kwargs: Any) -> tuple[BridgedFrame, _Spinner]:
    spinner = _Spinner(COVERAGE)
    return (BridgedFrame(spinner, COVERAGE, 0., 300., name='TEST', **kwargs), spinner)


def test_merge_intervals() -> None:
    assert merge_intervals([]).shape == (0, 2)
    assert merge_intervals([(5, 6), (1, 2), (2, 3), (2.5, 4), (8, 9)]).tolist() == [
        [1., 4.], [5., 6.], [8., 9.]]
    assert merge_intervals([(1, 10), (2, 3)]).tolist() == [[1., 10.]]


@pytest.mark.parametrize(('coverage', 'expected'), [
    ([(0., 100.)], []),
    ([(-5., 3.), (4., 6.), (9., 20.)], [(3., 4.), (6., 9.)]),
    ([(2., 3.)], [(0., 2.), (3., 10.)]),
    ([(-9., -1.), (11., 20.)], [(0., 10.)]),
    ([], [(0., 10.)]),
])
def test_coverage_gaps(coverage: list[tuple[float, float]],
                       expected: list[tuple[float, float]]) -> None:
    gaps = coverage_gaps(coverage, 0., 10.)
    assert gaps.shape == (len(expected), 2)
    assert gaps.tolist() == [list(gap) for gap in expected]


def test_gaps_are_classified() -> None:
    (frame, _) = _frame()
    assert frame.bridged_gaps.tolist() == [[100., 104.]]
    # The 26-s gap is too long; the 5 s at the end have no coverage after them.
    assert frame.long_gaps.tolist() == [[200., 226.], [295., 300.]]
    assert frame.show(2) == 'BridgedFrame("TEST")'

    (frame, _) = _frame(max_gap=3.)
    assert frame.bridged_gaps.shape == (0, 2)
    assert frame.long_gaps.tolist() == [[100., 104.], [200., 226.], [295., 300.]]

    (frame, _) = _frame(max_gap=30.)
    assert frame.bridged_gaps.tolist() == [[100., 104.], [200., 226.]]


def test_covered_times_are_exact_and_cached() -> None:
    (frame, spinner) = _frame()
    calls = len(spinner.calls)                      # the samples of the bridge
    times = np.array([[0., 50.5], [99.75, 150.], [50.5, 290.]])
    xform = frame.transform_at_time(oops.Scalar(times))
    assert xform.matrix.shape == (3, 2)
    assert not np.any(xform.matrix.mask)
    assert np.array_equal(xform.matrix.vals, _rz(RATE * times))
    assert np.array_equal(np.asarray(xform.omega.vals)[..., 2], np.full((3, 2), RATE))
    # One call, for the five distinct times.
    assert len(spinner.calls) == calls + 1
    assert sorted(spinner.calls[-1]) == [0., 50.5, 99.75, 150., 290.]

    frame.transform_at_time(oops.Scalar([50.5, 150.]))
    assert len(spinner.calls) == calls + 1


def test_short_gap_is_bridged() -> None:
    (frame, _) = _frame()
    times = np.linspace(100., 104., 17)
    xform = frame.transform_at_time(oops.Scalar(times))
    assert not np.any(xform.matrix.mask)
    assert np.allclose(xform.matrix.vals, _rz(RATE * times), atol=1.e-12)
    omega = np.asarray(xform.omega.vals)
    assert np.allclose(omega[:, 2], RATE, atol=1.e-12)
    assert np.allclose(omega[:, :2], 0., atol=1.e-12)


def test_long_gaps_and_outside_are_masked() -> None:
    (frame, _) = _frame()
    times = np.array([-1., 0., 200., 213., 226., 296., 300., 301.])
    expected = [True, False, False, True, False, True, True, True]
    assert frame.masked_times(times).tolist() == expected
    xform = frame.transform_at_time(oops.Scalar(times))
    assert np.asarray(xform.matrix.mask).tolist() == expected
    assert np.asarray(xform.omega.mask).tolist() == expected
    good = ~np.array(expected)
    matrices = np.asarray(xform.matrix.vals)
    assert np.array_equal(matrices[good], _rz(RATE * times[good]))

    # A scalar time, and an input mask.
    assert matrices.shape == (8, 3, 3)
    assert frame.transform_at_time(213.).matrix.mask
    assert not frame.transform_at_time(12.).matrix.mask
    masked = frame.transform_at_time(oops.Scalar([1., 2.], mask=[True, False]))
    assert np.asarray(masked.matrix.mask).tolist() == [True, False]


def test_rotates_like_a_cmatrix() -> None:
    (frame, _) = _frame()
    vector = oops.Vector3((1., 2., 3.))
    for t in (10., 102.):
        rotated = frame.transform_at_time(t).rotate(vector)
        cmatrix = oops.frame.Cmatrix(_rz(np.array(RATE * t)))
        expected = cmatrix.transform_at_time(t).rotate(vector)
        assert rotated is not None
        assert expected is not None
        assert np.allclose(np.asarray(rotated.vals), np.asarray(expected.vals),
                           atol=1.e-12)


def test_spice_sampler_calls_sxform(monkeypatch: pytest.MonkeyPatch) -> None:
    import cspyce

    calls: list[tuple[str, str, float]] = []

    def sxform(source: str, target: str, t: float) -> np.ndarray:
        calls.append((source, target, t))
        return np.full((6, 6), t)

    monkeypatch.setattr(cspyce, 'sxform', sxform)
    monkeypatch.setattr(cspyce, 'xf2rav',
                        lambda xform: (xform[:3, :3], np.full(3, -xform[0, 0])))
    (matrices, omegas) = spice_sampler('FRAME')(np.array([1., 2.]))
    assert calls == [('J2000', 'FRAME', 1.), ('J2000', 'FRAME', 2.)]
    assert matrices.tolist() == [np.full((3, 3), 1.).tolist(),
                                 np.full((3, 3), 2.).tolist()]
    assert omegas.tolist() == [[-1.] * 3, [-2.] * 3]


class _HostObs:
    """The parts of a host observation that bridged_frame reads."""

    def __init__(self) -> None:
        self.cadence = oops.cadence.Metronome(1000., 10., 10., 10)  # 1000 to 1100
        self.subfields = {'ck_object_id': -82000, 'spice_frame_name': 'TEST_FRAME'}
        self.frame = oops.frame.Cmatrix(oops.Matrix3(np.eye(3)))


@pytest.mark.parametrize(('coverage', 'bridged'), [
    ([(0., 2000.)], False),                    # covered, with the margin
    ([(985., 2000.)], True),                   # covered, but not the 20-s margin
    ([(0., 1050.), (1054., 2000.)], True),     # a 4-s gap
])
def test_bridged_frame(monkeypatch: pytest.MonkeyPatch,
                       coverage: list[tuple[float, float]], bridged: bool) -> None:
    from uvis_geometry import pointing

    ids: list[int] = []

    def fake_coverage(ck_id: int) -> np.ndarray:
        ids.append(ck_id)
        return merge_intervals(coverage)

    names: list[str] = []

    def fake_sampler(name: str) -> _Spinner:
        names.append(name)
        return _Spinner(coverage)

    monkeypatch.setattr(pointing, 'ck_coverage', fake_coverage)
    monkeypatch.setattr(pointing, 'spice_sampler', fake_sampler)
    host_obs = _HostObs()
    frame = bridged_frame(host_obs, max_gap=5.)
    assert ids == [-82000]
    if not bridged:
        assert frame is host_obs.frame
        return
    assert isinstance(frame, BridgedFrame)
    assert names == ['TEST_FRAME']
    assert frame.origin is host_obs.frame.origin
    assert frame.show(2) == 'BridgedFrame("TEST_FRAME")'
    # The frame is defined from 20 s before the first readout to 20 s after the last.
    assert not frame.masked_times(np.array([1000., 1052., 1100.])).any()


##########################################################################################
# The toy system, with a long gap in the middle of its readouts
##########################################################################################

def _toy_frame(coverage: list[tuple[float, float]]) -> BridgedFrame:
    """The toy instrument's fixed pointing, covered only where `coverage` says."""

    matrix = toy.instrument_cmatrix(0.)

    def fixed(times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        for t in times:
            assert any(a <= t <= b for (a, b) in coverage)
        return (np.broadcast_to(matrix, (len(times), 3, 3)), np.zeros((len(times), 3)))

    return BridgedFrame(fixed, coverage, toy.T0 - 30., toy.T0 + 70.)


@pytest.mark.usefixtures('toy')
def test_toy_geometry_with_a_long_gap() -> None:
    # Readouts start every 10 s at T0 and last 10 s. The gap (T0 + 12, T0 + 28) covers
    # the middle and end of readout 1 and the start and middle of readout 2.
    frame = _toy_frame([(toy.T0 - 40., toy.T0 + 12.), (toy.T0 + 28., toy.T0 + 80.)])
    product = toy.toy_product(frame=frame)

    drifts = readout_smear(product.obs)
    assert np.isnan(drifts).tolist() == [False, True, True, False]
    assert smear_statistics(drifts) == (0., 0.)

    geometry = compute_geometry(product)
    times = geometry.tables['GENERAL_GEOM'][0]['TIME_ET']       # (NT, NZ)
    in_gap = (times > toy.T0 + 12.) & (times < toy.T0 + 28.)
    assert in_gap.sum() == 4
    for name in ('RA', 'DEC'):
        values = geometry.tables['GENERAL_GEOM'][0][name]
        assert np.array_equal(np.isnan(values).all(axis=(2, 3)), in_gap)
        assert not np.isnan(values[~in_gap]).any()
    saturn = geometry.tables['BODY_GEOM'][0]
    assert np.isnan(saturn['EMISSION_ANGLE'][in_gap]).all()
    assert (saturn['RING_SHADOW_FLAG'][in_gap] == 255).all()


def test_smear_statistics() -> None:
    assert smear_statistics(np.array([1., np.nan, 3., 2., np.inf])) == (2.5, np.inf)
    assert smear_statistics(np.array([np.nan, np.nan])) == (0., 0.)
    assert smear_statistics(np.array([0.5])) == (0.5, 0.5)


##########################################################################################
# With SPICE: EUV2012_183_21_03 spans a 4-s gap between two reconstructed C kernels
##########################################################################################

GAP = (394459264., 394459268.)          # about 2012-07-01T23:59:56 to 00:00:00 UTC


@pytest.fixture(scope='module')
def gap_product() -> Any:
    from uvis_geometry.products import load_product

    (product,) = load_product(LABELS / 'EUV2012_183_21_03.LBL')
    return product


@pytest.mark.spice
def test_ck_coverage_has_the_gap(gap_product: Any) -> None:
    (t0, t1) = (float(t) for t in gap_product.obs.cadence.time)
    gaps = coverage_gaps(ck_coverage(-82000), t0, t1)
    assert gaps.shape == (1, 2)
    assert np.allclose(gaps[0], GAP, atol=1.)


def test_ck_coverage_without_kernels(monkeypatch: pytest.MonkeyPatch) -> None:
    import cspyce

    monkeypatch.setattr(cspyce, 'ktotal', lambda kind: 0)
    assert ck_coverage(-82000).shape == (0, 2)


@pytest.mark.spice
def test_spice_gap_is_bridged(gap_product: Any) -> None:
    import cspyce

    frame = gap_product.obs.frame
    assert isinstance(frame, BridgedFrame)
    assert frame.long_gaps.shape == (0, 2)
    assert frame.bridged_gaps.shape == (1, 2)
    (a, b) = frame.bridged_gaps[0]

    # Exact where covered.
    times = np.array([a - 100., a, b, b + 0.3, b + 1000.])
    xform = frame.transform_at_time(oops.Scalar(times))
    expected = [cspyce.pxform('J2000', 'CASSINI_UVIS_EUV', t) for t in times]
    assert np.allclose(xform.matrix.vals, expected, atol=1.e-12)

    # Smooth inside the gap: the boresight keeps moving steadily, with no jump.
    times = np.linspace(a - 2., b + 2., 33)
    boresight = np.asarray(frame.transform_at_time(oops.Scalar(times)).matrix.vals)[:, 2]
    steps = np.arccos(np.clip(np.sum(boresight[1:] * boresight[:-1], axis=1), -1., 1.))
    assert steps.max() < 1.6 * steps.min()

    # The geometry has no NaN near the gap.
    from uvis_geometry.general_geom import general_geom_chunk
    from uvis_geometry.sampling import Sampling

    sampling = Sampling.for_observation(gap_product.obs)
    z = int(np.searchsorted(sampling.times[0], a))
    zslice = slice(z - 2, z + 2)
    general = general_geom_chunk(sampling.backplane(zslice), sampling, zslice)
    assert not np.isnan(general['RA']).any()


@pytest.mark.spice
def test_spice_gap_masked_when_long(gap_product: Any) -> None:
    from uvis_geometry.general_geom import general_geom_chunk
    from uvis_geometry.products import load_product
    from uvis_geometry.sampling import Sampling

    (product,) = load_product(LABELS / 'EUV2012_183_21_03.LBL', max_gap=1.)
    frame = product.obs.frame
    assert frame.bridged_gaps.shape == (0, 2)
    (a, b) = frame.long_gaps[0]

    sampling = Sampling.for_observation(product.obs)
    z = int(np.searchsorted(sampling.times[0], a))
    zslice = slice(z - 2, z + 2)
    general = general_geom_chunk(sampling.backplane(zslice), sampling, zslice)
    times = sampling.times[:, zslice]
    in_gap = (times > a) & (times < b)
    assert in_gap.any()
    assert np.array_equal(np.isnan(general['RA']).all(axis=(2, 3)), in_gap)
    assert not np.isnan(general['RA'][~in_gap]).any()


@pytest.mark.spice
def test_covered_product_keeps_the_host_frame() -> None:
    from uvis_geometry.products import load_product

    (product,) = load_product(LABELS / 'EUV2013_047_09_33.LBL')
    assert product.obs.frame is product.host_obs.frame
    assert bridged_frame(product.host_obs) is product.host_obs.frame


@pytest.mark.spice
def test_spice_sampler() -> None:
    import cspyce

    from uvis_geometry.products import load_product

    load_product(LABELS / 'EUV2013_047_09_33.LBL')         # loads the kernels
    t = 414279307.7
    (matrices, omegas) = spice_sampler('CASSINI_UVIS_EUV')(np.array([t, t + 1.]))
    assert matrices.shape == (2, 3, 3)
    assert omegas.shape == (2, 3)
    assert np.allclose(matrices[0], cspyce.pxform('J2000', 'CASSINI_UVIS_EUV', t))


def test_max_bridged_gap() -> None:
    assert MAX_BRIDGED_GAP == 10.
