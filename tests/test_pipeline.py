##########################################################################################
# tests/test_pipeline.py
##########################################################################################

import dataclasses
from pathlib import Path
from typing import Any

import pytest
from astropy.io import fits
from filecache import FCPath

import tests.toy_system as toy
from uvis_geometry import pipeline
from uvis_geometry.pipeline import (
    MANIFEST_FIELDS,
    Result,
    Status,
    kernel_hash,
    process_day,
    process_label,
)
from uvis_geometry.products import NotAQubeError, Window, WindowObservation
from uvis_geometry.walker import LabelFile

DAY = 'D2099_001'
VOLUME = 'COUVIS_0099'


def _label(product_id: str = toy.PRODUCT_ID) -> LabelFile:
    path = FCPath(f'/nowhere/{VOLUME}/DATA/{DAY}/{product_id}.LBL')
    return LabelFile(path, VOLUME, DAY)


def _windows(count: int) -> tuple[WindowObservation, ...]:
    """Toy products of `count` windows, each of 32 rows."""

    products = []
    for index in range(count):
        ymin = 32 * (index % 2)
        product = toy.toy_product(ymin=ymin, ymax=ymin + 31)
        window = Window(index, count, 0, 1023, ymin, ymin + 31, 1, 1)
        products.append(dataclasses.replace(product, window=window))
    return tuple(products)


class _Loader:
    """A stand-in for load_product that records its calls."""

    def __init__(self, result: Any) -> None:
        self.result = result
        self.calls: list[FCPath] = []

    def __call__(self, path: FCPath) -> tuple[WindowObservation, ...]:
        self.calls.append(path)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


@pytest.fixture
def loader(monkeypatch: pytest.MonkeyPatch) -> _Loader:
    stub = _Loader(_windows(1))
    monkeypatch.setattr(pipeline, 'load_product', stub)
    return stub


def _out(tmp_path: Path, name: str) -> Path:
    return tmp_path / VOLUME / 'DATA' / DAY / name


@pytest.mark.usefixtures('toy')
def test_writes_one_window(loader: _Loader, tmp_path: Path) -> None:
    (result,) = process_label(_label(), tmp_path)
    path = _out(tmp_path, f'{toy.PRODUCT_ID}_geom.fits')
    assert loader.calls == [_label().path]
    assert result.status is Status.WRITTEN
    assert (result.volume, result.day, result.product_id, result.window) == (
        VOLUME, DAY, toy.PRODUCT_ID, '')
    assert result.path == str(path)
    assert (result.nz, result.nt, result.nyg) == (4, 3, 32)
    assert result.bodies == 'SATURN BIGMOON'            # the toy system's bodies
    assert result.rings is True
    assert result.elapsed > 0.
    assert result.kernel_hash == kernel_hash(toy.KERNELS)
    assert (result.reason, result.details) == ('', '')
    with fits.open(path) as hdul:
        assert hdul[0].header['SRCLABEL'] == f'DATA/{DAY}/{toy.PRODUCT_ID}.LBL'
        assert hdul[0].header['NYG'] == 32


@pytest.mark.usefixtures('toy')
def test_skips_and_overwrites(loader: _Loader, tmp_path: Path) -> None:
    path = _out(tmp_path, f'{toy.PRODUCT_ID}_geom.fits')
    path.parent.mkdir(parents=True)
    path.write_bytes(b'old')

    # An existing single-window file is skipped without reading the label.
    (result,) = process_label(_label(), tmp_path)
    assert result.status is Status.SKIPPED
    assert (result.reason, result.path, result.window) == ('exists', str(path), '')
    assert loader.calls == []
    assert path.read_bytes() == b'old'

    (result,) = process_label(_label(), tmp_path, overwrite=True)
    assert result.status is Status.WRITTEN
    assert path.read_bytes()[:6] == b'SIMPLE'


def test_dry_run(loader: _Loader, tmp_path: Path) -> None:
    (result,) = process_label(_label(), tmp_path, dry_run=True)
    assert result.status is Status.PLANNED
    assert result.path == str(_out(tmp_path, f'{toy.PRODUCT_ID}_geom.fits'))
    assert loader.calls == []
    assert not any(tmp_path.iterdir())


@pytest.mark.usefixtures('toy')
def test_several_windows(loader: _Loader, tmp_path: Path) -> None:
    loader.result = _windows(3)
    existing = _out(tmp_path, f'{toy.PRODUCT_ID}B_geom.fits')
    existing.parent.mkdir(parents=True)
    existing.write_bytes(b'old')

    results = process_label(_label(), tmp_path)
    assert [(r.window, r.status) for r in results] == [
        ('A', Status.WRITTEN), ('B', Status.SKIPPED), ('C', Status.WRITTEN)]
    assert results[1].path == str(existing)
    assert existing.read_bytes() == b'old'
    for letter in 'AC':
        with fits.open(_out(tmp_path, f'{toy.PRODUCT_ID}{letter}_geom.fits')) as hdul:
            assert hdul[0].header['WINDOW'] == letter
            assert hdul[0].header['NWINDOWS'] == 3


def test_not_a_qube(loader: _Loader, tmp_path: Path) -> None:
    loader.result = NotAQubeError('EUV2099_001_00_00 is a SPECTRUM, not a QUBE')
    (result,) = process_label(_label(), tmp_path)
    assert result.status is Status.NOT_QUBE
    assert result.reason == 'EUV2099_001_00_00 is a SPECTRUM, not a QUBE'
    # Not an error, even when strict.
    (result,) = process_label(_label(), tmp_path, strict=True)
    assert result.status is Status.NOT_QUBE


def test_unreadable_label(loader: _Loader, tmp_path: Path) -> None:
    loader.result = OSError('no such\nlabel')
    (result,) = process_label(_label(), tmp_path)
    assert result.status is Status.ERROR
    assert result.reason == 'OSError: no such label'
    assert result.window == ''
    assert 'Traceback' in result.details
    assert 'OSError: no such' in result.details

    with pytest.raises(OSError, match='no such'):
        process_label(_label(), tmp_path, strict=True)


@pytest.mark.usefixtures('toy')
def test_failed_window(loader: _Loader, tmp_path: Path,
                       monkeypatch: pytest.MonkeyPatch) -> None:
    loader.result = _windows(2)
    compute = pipeline.compute_geometry

    def flaky(product: WindowObservation, **kwargs: Any) -> Any:
        if product.window.index == 0:
            raise ValueError('bad window')
        return compute(product, **kwargs)

    monkeypatch.setattr(pipeline, 'compute_geometry', flaky)
    results = process_label(_label(), tmp_path)
    assert [(r.window, r.status) for r in results] == [('A', Status.ERROR),
                                                       ('B', Status.WRITTEN)]
    assert results[0].reason == 'ValueError: bad window'
    assert results[0].path == str(_out(tmp_path, f'{toy.PRODUCT_ID}A_geom.fits'))
    assert not Path(results[0].path).exists()

    with pytest.raises(ValueError, match='bad window'):
        process_label(_label(), tmp_path, overwrite=True, strict=True)


def test_process_day(loader: _Loader, tmp_path: Path) -> None:
    labels = [_label('EUV2099_001_00_00'), _label('FUV2099_001_00_01')]
    results = process_day(labels, tmp_path, dry_run=True)
    assert [r.product_id for r in results] == ['EUV2099_001_00_00', 'FUV2099_001_00_01']
    assert {r.status for r in results} == {Status.PLANNED}


def test_kernel_hash() -> None:
    names = ['a.bsp', 'b.bc', 'c.tls']
    assert len(kernel_hash(names)) == 12
    assert kernel_hash(names) == kernel_hash(['/k/c.tls', 'b.bc', 'a.bsp', 'a.bsp'])
    assert kernel_hash(names) != kernel_hash(names[:2])


def test_manifest_row() -> None:
    result = Result(VOLUME, DAY, toy.PRODUCT_ID, 'A', '/out/x.fits', Status.WRITTEN,
                    nz=4, nt=3, nyg=32, bodies='SATURN TITAN', rings=False,
                    elapsed=1.23456, kernel_hash='abc', details='not in the manifest')
    row = result.manifest_row()
    assert tuple(row) == MANIFEST_FIELDS
    assert row == {'volume': VOLUME, 'day': DAY, 'product_id': toy.PRODUCT_ID,
                   'window': 'A', 'path': '/out/x.fits', 'status': 'written',
                   'reason': '', 'nz': '4', 'nt': '3', 'nyg': '32',
                   'bodies': 'SATURN TITAN', 'rings': 'False', 'elapsed': '1.23',
                   'kernel_hash': 'abc'}
    unknown = dataclasses.replace(result, rings=None)
    assert unknown.manifest_row()['rings'] == ''
