##########################################################################################
# tests/test_products.py
##########################################################################################

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import oops
import pytest
from pdsparser import Pds3Label

from uvis_geometry import products
from uvis_geometry.pointing import MAX_BRIDGED_GAP
from uvis_geometry.products import (
    DETECTOR_LINES,
    KERNEL_OPTIONS,
    NotAQubeError,
    ProductError,
    Window,
    full_slit_fov,
    geometry_observation,
    load_product,
    windows_from_label,
)

LABELS = Path(__file__).parent / 'data' / 'labels'

EUV_LO = (0.002, 0.001 * DETECTOR_LINES)    # EUV low-resolution slit, radians


def _label(name: str) -> dict[str, Any]:
    return Pds3Label(LABELS / f'{name}.LBL').as_dict()


##########################################################################################
# windows_from_label
##########################################################################################

# (label, [(suffix, ymin, ymax, ybin, xmin, xmax, xbin, nyg), ...])
WINDOWS = {
    'EUV2012_242_00_39': [('', 2, 61, 1, 0, 1023, 1, 60)],
    'EUV2013_047_09_33': [('', 15, 46, 1, 0, 1023, 1, 32)],
    'EUV2004_018_01_12': [('', 0, 63, 64, 0, 1023, 8, 64)],
    'EUV2002_198_03_26': [('', 0, 63, 1, 0, 1023, 512, 64)],
    'FUV2001_082_03_25': [('', 0, 63, 64, 0, 1023, 16, 64)],
    'FUV2001_001_02_12': [('A', 23, 40, 1, 0, 1023, 2, 18),
                          ('B', 0, 22, 23, 0, 1023, 4, 23),
                          ('C', 41, 63, 23, 0, 1023, 4, 23)],
}


@pytest.mark.parametrize('name', sorted(WINDOWS))
def test_windows_from_label(name: str) -> None:
    windows = windows_from_label(_label(name))
    got = [(w.suffix, w.img_ymin, w.img_ymax, w.img_ybin, w.img_xmin, w.img_xmax,
            w.img_xbin, w.nyg) for w in windows]
    assert got == WINDOWS[name]
    for (index, window) in enumerate(windows):
        assert (window.index, window.count) == (index, len(windows))
        assert window.line_window == (window.img_ymin, window.img_ymax + 1)


def _qube(**changes: Any) -> dict[str, Any]:
    qube = {'UL_CORNER_BAND': 0, 'LR_CORNER_BAND': 1023, 'UL_CORNER_LINE': 2,
            'LR_CORNER_LINE': 61, 'BAND_BIN': 1, 'LINE_BIN': 1}
    qube.update(changes)
    return {'PRODUCT_ID': 'EUV2012_242_00_39', 'QUBE': qube}


@pytest.mark.parametrize(('changes', 'message'), [
    ({'LINE_BIN': None}, 'not an integer'),
    ({'LINE_BIN': True}, 'not an integer'),
    ({'UL_CORNER_LINE': [2, 3]}, 'inconsistent lengths'),
    ({k: [] for k in ('UL_CORNER_BAND', 'LR_CORNER_BAND', 'UL_CORNER_LINE',
                      'LR_CORNER_LINE', 'BAND_BIN', 'LINE_BIN')}, 'inconsistent'),
    ({'LR_CORNER_LINE': 64}, 'invalid line window'),
    ({'UL_CORNER_LINE': 62}, 'invalid line window'),
    ({'UL_CORNER_BAND': -1}, 'invalid band window'),
    ({'BAND_BIN': 0}, 'invalid binning'),
])
def test_windows_from_label_rejects(changes: dict[str, Any], message: str) -> None:
    with pytest.raises(ProductError, match=message):
        windows_from_label(_qube(**changes))


def test_windows_from_label_missing() -> None:
    label = _qube()
    del label['QUBE']['LINE_BIN']
    with pytest.raises(ProductError, match='LINE_BIN is missing'):
        windows_from_label(label)
    with pytest.raises(NotAQubeError, match='no QUBE'):
        windows_from_label({'PRODUCT_ID': 'HDAC2012_242_00_39'})


##########################################################################################
# full_slit_fov and geometry_observation, with synthetic host observations
##########################################################################################

def _detector_fov() -> oops.fov.FlatFOV:
    return oops.fov.FlatFOV((EUV_LO[0], EUV_LO[1] / DETECTOR_LINES), (1, DETECTOR_LINES))


def _window(ymin: int, ymax: int, ybin: int = 1, index: int = 0,
            count: int = 1) -> Window:
    return Window(index, count, 0, 1023, ymin, ymax, 1, ybin)


def _host_obs(window: Window, nz: int = 5, *, one_line: bool = False,
              **subfields: Any) -> Any:
    """A host-like observation built without SPICE, as CassiniUVIS builds it."""
    cadence = oops.cadence.Metronome(100., 10., 10., nz)
    fov: Any
    fields: dict[str, Any] = {'product_type': 'QUBE', 'detector': 'EUV',
                              'basename': 'X.LBL', 'line_window': window.line_window,
                              'data': np.zeros(3)}
    fields.update(subfields)
    if one_line:
        fov = oops.fov.FlatFOV(EUV_LO, (1, 1))
        return oops.observation.Pixel(('t', 'b'), cadence=cadence, fov=fov, path='SSB',
                                      frame='J2000', **fields)
    fov = _detector_fov()
    if window.line_window != (0, DETECTOR_LINES):
        fov = oops.fov.SliceFOV(fov, (0, window.img_ymin), (1, window.nyg))
    if window.img_ybin > 1:
        fov = oops.fov.SubsampledFOV(fov, (1, window.img_ybin))
    return oops.observation.TimedImage(('v', 'ut', 'b'), cadence=cadence, fov=fov,
                                       path='SSB', frame='J2000', **fields)


def _scale(fov: Any) -> tuple[float, ...]:
    return tuple(float(x) for x in np.ravel(fov.uv_scale.vals))


def test_full_slit_fov_unwraps_slice_and_subsample() -> None:
    detector = _detector_fov()
    wrapped = oops.fov.SubsampledFOV(oops.fov.SliceFOV(detector, (0, 8), (1, 16)), (1, 4))
    assert full_slit_fov(wrapped) is detector
    assert full_slit_fov(detector) is detector


def test_full_slit_fov_splits_a_one_line_fov() -> None:
    fov = full_slit_fov(oops.fov.FlatFOV(EUV_LO, (1, 1)))
    assert tuple(np.ravel(fov.uv_shape.vals)) == (1, DETECTOR_LINES)
    assert _scale(fov) == pytest.approx((EUV_LO[0], EUV_LO[1] / DETECTOR_LINES))


def test_full_slit_fov_rejects() -> None:
    with pytest.raises(ProductError, match='shape'):
        full_slit_fov(oops.fov.FlatFOV((0.001, 0.001), (2, 64)))
    with pytest.raises(ProductError, match='unexpected detector FOV NullFOV'):
        full_slit_fov(oops.fov.NullFOV())


@pytest.mark.parametrize(('ymin', 'ymax', 'ybin', 'one_line'), [
    (2, 61, 1, False),      # windowed, unbinned
    (0, 63, 1, False),      # full slit, unbinned
    (8, 23, 4, False),      # windowed and binned: backplanes stay unbinned
    (0, 63, 64, True),      # binned to one line on board
    (16, 47, 32, True),     # one line from a partial window
])
def test_geometry_observation(ymin: int, ymax: int, ybin: int, one_line: bool) -> None:
    window = _window(ymin, ymax, ybin)
    host = _host_obs(window, one_line=one_line, target='SATURN')
    obs: Any = geometry_observation(host, window)

    assert obs.__class__.__name__ == 'TimedImage'
    assert tuple(int(n) for n in obs.shape) == (window.nyg, 5)
    assert tuple(int(n) for n in obs.uv_shape) == (5, window.nyg)
    assert tuple(int(n) for n in obs.fov.uv_shape.vals) == (1, window.nyg)
    assert _scale(obs.fov) == pytest.approx((EUV_LO[0], EUV_LO[1] / DETECTOR_LINES))
    assert obs.cadence is host.cadence
    assert obs.path is host.path
    assert obs.frame is host.frame
    assert obs.subfields['window'] is window
    assert obs.subfields['target'] == 'SATURN'
    assert 'data' not in obs.subfields

    # Row j of the geometry FOV is detector row ymin + j: its line of sight matches
    # that of the same row of the unwindowed detector FOV.
    detector = _detector_fov()
    for j in (0, window.nyg - 1):
        los = obs.fov.los_from_uv((0.5, j + 0.5))
        expected = detector.los_from_uv((0.5, ymin + j + 0.5))
        assert np.allclose(los.vals, expected.vals)


##########################################################################################
# load_product, with the host replaced by a fake
##########################################################################################

@pytest.fixture
def fake_host(monkeypatch: pytest.MonkeyPatch,
              ) -> Callable[[Any], list[dict[str, Any]]]:
    """Replace CassiniUVIS.initialize and from_file; return a function that sets the
    observation(s) from_file returns and gives the recorded initialize calls.

    bridged_frame is replaced too: it returns the host observation's frame, and records
    its calls in the attribute `bridged` of the function returned."""
    from host_cassini.oops import CassiniUVIS

    calls: list[dict[str, Any]] = []
    result: list[Any] = []

    def initialize(**kwargs: Any) -> None:
        calls.append(kwargs)

    def from_file(fileinfo: Any, **kwargs: Any) -> Any:
        assert kwargs == {'astrometry': True, 'enclose': False}
        return result[0]

    bridged: list[tuple[Any, float]] = []

    def bridged_frame(host_obs: Any, *, max_gap: float) -> Any:
        bridged.append((host_obs, max_gap))
        return host_obs.frame

    monkeypatch.setattr(CassiniUVIS, 'initialize', staticmethod(initialize))
    monkeypatch.setattr(CassiniUVIS, 'from_file', staticmethod(from_file))
    monkeypatch.setattr(products, 'bridged_frame', bridged_frame)

    def set_result(value: Any) -> list[dict[str, Any]]:
        result[:] = [value]
        return calls

    set_result.bridged = bridged                    # type: ignore[attr-defined]
    return set_result


def test_load_product_one_window(fake_host: Callable[[Any], list[dict[str, Any]]],
                                 ) -> None:
    window = _window(2, 61)
    host = _host_obs(window, label_dict=_qube())
    calls = fake_host(host)
    (product,) = load_product('EUV2012_242_00_39.LBL')
    assert calls == [dict(KERNEL_OPTIONS)]
    assert fake_host.bridged == [(host, MAX_BRIDGED_GAP)]   # type: ignore[attr-defined]
    assert product.obs.frame is host.frame
    assert product.window == window
    assert product.host_obs is host
    assert product.nz == 5
    assert tuple(int(n) for n in product.obs.shape) == (60, 5)


def test_load_product_three_windows(fake_host: Callable[[Any], list[dict[str, Any]]],
                                    ) -> None:
    label = _label('FUV2001_001_02_12')
    windows = windows_from_label(label)
    hosts = tuple(_host_obs(w, nz=1, label_dict=label) for w in windows)
    fake_host(hosts)
    result = load_product('FUV2001_001_02_12.LBL')
    assert [p.window.suffix for p in result] == ['A', 'B', 'C']
    assert [int(p.obs.shape[0]) for p in result] == [18, 23, 23]


@pytest.mark.parametrize(('subfields', 'error', 'message'), [
    ({'product_type': 'TIME_SERIES'}, NotAQubeError, 'TIME_SERIES, not a QUBE'),
    ({'detector': 'HDAC'}, NotAQubeError, 'HDAC detector'),
    ({'line_window': (0, 64)}, ProductError, 'does not match'),
    ({'label_dict': {'QUBE': dict(_qube()['QUBE'], UL_CORNER_LINE=[2, 2],
                                  LR_CORNER_LINE=[61, 61], UL_CORNER_BAND=[0, 0],
                                  LR_CORNER_BAND=[1023, 1023], BAND_BIN=[1, 1],
                                  LINE_BIN=[1, 1])}},
     ProductError, '2 windows but the host returned 1'),
])
def test_load_product_rejects(fake_host: Callable[[Any], list[dict[str, Any]]],
                              subfields: dict[str, Any], error: type[Exception],
                              message: str) -> None:
    fields: dict[str, Any] = {'label_dict': _qube()}
    fields.update(subfields)
    fake_host(_host_obs(_window(2, 61), **fields))
    with pytest.raises(error, match=message):
        load_product('X.LBL')


##########################################################################################
# load_product with the real host and SPICE
##########################################################################################

@pytest.mark.spice
@pytest.mark.parametrize('name', sorted(WINDOWS))
def test_load_product_with_spice(name: str) -> None:
    result = load_product(LABELS / f'{name}.LBL')
    expected = WINDOWS[name]
    assert len(result) == len(expected)
    nz = Pds3Label(LABELS / f'{name}.LBL').as_dict()['QUBE']['CORE_ITEMS'][2]
    for (product, (suffix, ymin, ymax, ybin, *_, nyg)) in zip(result, expected,
                                                               strict=True):
        assert product.window.suffix == suffix
        assert (product.window.img_ymin, product.window.img_ymax) == (ymin, ymax)
        assert product.window.img_ybin == ybin
        assert product.nz == nz
        assert tuple(int(n) for n in product.obs.shape) == (nyg, nz)
        assert product.obs.path is product.host_obs.path
        assert product.obs.frame is product.host_obs.frame
        assert product.obs.subfields['spice_kernels'] == (
            product.host_obs.subfields['spice_kernels'])


@pytest.mark.spice
def test_kernel_options_are_used() -> None:
    from host_cassini.oops import CassiniUVIS

    load_product(LABELS / 'EUV2012_242_00_39.LBL')
    assert getattr(CassiniUVIS, '_initialized')  # noqa: B009
    assert products.KERNEL_OPTIONS['asof'] == '2026-12-12'
