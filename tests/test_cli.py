##########################################################################################
# tests/test_cli.py
##########################################################################################

import csv
import runpy
import shutil
import sys
from pathlib import Path
from typing import Any

import pytest
from astropy.io import fits
from filecache import FCPath

from uvis_geometry import __version__
from uvis_geometry.cli import Manifest, day_batches, main, parse_args, run
from uvis_geometry.pipeline import MANIFEST_FIELDS, Result, Status
from uvis_geometry.walker import LabelFile

LABELS = Path(__file__).parent / 'data' / 'labels'

#: The source tree that the stub worker sees, as (volume, day, product ID).
TREE = [
    ('COUVIS_0001', 'D2001_001', 'FUV2001_001_02_12'),
    ('COUVIS_0001', 'D2001_001', 'FUV2001_001_03_00'),
    ('COUVIS_0001', 'D2001_082', 'FUV2001_082_03_25'),
    ('COUVIS_0002', 'D2002_198', 'EUV2002_198_03_26'),
]


def _tree(root: Path, entries: list[tuple[str, str, str]] = TREE) -> Path:
    """A source tree of empty labels."""

    for (volume, day, product_id) in entries:
        directory = root / volume / 'DATA' / day
        directory.mkdir(parents=True, exist_ok=True)
        (directory / f'{product_id}.LBL').write_text('')
    return root


# Stub workers: module-level, so that spawned worker processes can import them.

def fake_day(labels: list[LabelFile], out_root: Path, *, overwrite: bool,
             dry_run: bool, strict: bool) -> list[Result]:
    """One result per label: an error for FUV2001_082_03_25, written otherwise."""

    results = []
    for label in labels:
        if label.product_id == 'FUV2001_082_03_25':
            if strict:
                raise RuntimeError('strict failure')
            results.append(Result(label.volume, label.day, label.product_id, '',
                                  str(out_root / label.product_id), Status.ERROR,
                                  reason='RuntimeError: boom',
                                  details='Traceback (most recent call last):\n  boom\n'))
            continue
        status = Status.SKIPPED if not overwrite and label.day == 'D2002_198' else (
            Status.WRITTEN)
        results.append(Result(label.volume, label.day, label.product_id, 'A',
                              str(out_root / label.product_id), status,
                              reason='exists' if status is Status.SKIPPED else '',
                              nz=12, nt=3, nyg=32, bodies='SATURN', rings=True,
                              elapsed=0.5))
    return results


def fake_ok_day(labels: list[LabelFile], out_root: Path, **options: Any) -> list[Result]:
    """Every label written."""

    return [Result(label.volume, label.day, label.product_id, '', str(out_root),
                   Status.WRITTEN, rings=False) for label in labels]


def fake_not_qube_day(labels: list[LabelFile], out_root: Path,
                      **options: Any) -> list[Result]:
    """Every label not a QUBE."""

    return [Result(label.volume, label.day, label.product_id, '', str(out_root),
                   Status.NOT_QUBE, reason='a SPECTRUM, not a QUBE') for label in labels]


def test_parse_args_defaults() -> None:
    args = parse_args(['src', 'out'])
    assert args.src_root == 'src'
    assert args.out_root == Path('out')
    assert args.volumes is None
    assert args.workers == 1
    assert args.overwrite is False
    assert args.dry_run is False
    assert args.limit is None
    assert args.manifest is None
    assert args.strict is False
    assert args.log is None


def test_parse_args_options() -> None:
    args = parse_args(['src', 'out', '--volumes', 'COUVIS_0040', '41-45', '--workers',
                       '4', '--overwrite', '--dry-run', '--limit', '10', '--manifest',
                       'run.csv', '--strict', '--log', 'run.log', '-v'])
    assert args.volumes == ['COUVIS_0040', '41-45']
    assert (args.workers, args.limit) == (4, 10)
    assert args.overwrite
    assert args.dry_run
    assert args.strict
    assert args.verbose
    assert (args.manifest, args.log) == (Path('run.csv'), Path('run.log'))
    assert parse_args(['src', 'out', '--skip-existing']).overwrite is False


@pytest.mark.parametrize('argv', [
    ['src'],
    ['src', 'out', '--workers', '0'],
    ['src', 'out', '--limit', 'x'],
    ['src', 'out', '--overwrite', '--skip-existing'],
    ['src', 'out', '-v', '-q'],
])
def test_parse_args_errors(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        parse_args(argv)
    assert info.value.code == 2
    assert 'usage: uvis-geometry' in capsys.readouterr().err


def test_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as info:
        parse_args(['--version'])
    assert info.value.code == 0
    assert capsys.readouterr().out == f'uvis-geometry {__version__}\n'


def test_python_dash_m(monkeypatch: pytest.MonkeyPatch,
                       capsys: pytest.CaptureFixture[str]) -> None:
    monkeypatch.setattr(sys, 'argv', ['uvis_geometry', '--version'])
    with pytest.raises(SystemExit) as info:
        runpy.run_module('uvis_geometry', run_name='__main__')
    assert info.value.code == 0
    assert __version__ in capsys.readouterr().out


def test_day_batches() -> None:
    labels = [LabelFile(FCPath(f'/{v}/DATA/{d}/{p}.LBL'), v, d) for (v, d, p) in TREE]
    batches = list(day_batches(labels))
    assert [[label.product_id for label in batch] for batch in batches] == [
        ['FUV2001_001_02_12', 'FUV2001_001_03_00'], ['FUV2001_082_03_25'],
        ['EUV2002_198_03_26']]
    assert list(day_batches([])) == []


def test_manifest_appends(tmp_path: Path) -> None:
    path = tmp_path / 'logs' / 'run.csv'
    result = Result('COUVIS_0001', 'D2001_001', 'FUV2001_001_02_12', '', 'x.fits',
                    Status.WRITTEN)
    for _ in range(2):
        manifest = Manifest(path)
        manifest.write(result)
        manifest.close()
    with path.open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert tuple(rows[0]) == MANIFEST_FIELDS
    assert rows[1]['product_id'] == 'FUV2001_001_02_12'


def test_main(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = _tree(tmp_path / 'src')
    manifest = tmp_path / 'run.csv'
    log = tmp_path / 'logs' / 'run.log'
    status = main([str(src), str(tmp_path / 'out'), '--manifest', str(manifest),
                   '--log', str(log)], worker=fake_day)
    assert status == 1

    err = capsys.readouterr().err
    assert ('written COUVIS_0001/DATA/D2001_001/FUV2001_001_02_12A: NZ 12, NT 3, '
            'NYG 32, SATURN; rings; 0.5 s') in err
    assert ('failed COUVIS_0001/DATA/D2001_082/FUV2001_082_03_25: '
            'RuntimeError: boom') in err
    assert 'skipped COUVIS' not in err              # DEBUG, so in the log file only
    assert 'Traceback' not in err
    assert err.endswith('done: 2 written, 1 skipped, 1 error\n')

    text = log.read_text()
    assert 'DEBUG skipped COUVIS_0002/DATA/D2002_198/EUV2002_198_03_26A: exists' in text
    assert 'Traceback (most recent call last):\n  boom\n' in text

    with manifest.open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert [(r['product_id'], r['status']) for r in rows] == [
        ('FUV2001_001_02_12', 'written'), ('FUV2001_001_03_00', 'written'),
        ('FUV2001_082_03_25', 'error'), ('EUV2002_198_03_26', 'skipped')]


def test_main_options(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = str(_tree(tmp_path / 'src'))
    out = str(tmp_path / 'out')

    assert main([src, out, '--volumes', '2', '--overwrite'], worker=fake_day) == 0
    assert capsys.readouterr().err.endswith('done: 1 written\n')

    assert main([src, out, '--limit', '2', '-q'], worker=fake_day) == 0
    assert capsys.readouterr().err == 'done: 2 written\n'

    assert main([src, out, '-v'], worker=fake_day) == 1
    err = capsys.readouterr().err
    assert 'skipped COUVIS_0002' in err
    assert '  boom' in err

    with pytest.raises(RuntimeError, match='strict failure'):
        main([src, out, '--strict'], worker=fake_day)


def test_main_not_qube(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = str(_tree(tmp_path / 'src'))
    assert main([src, str(tmp_path / 'out'), '--volumes', '2'],
                worker=fake_not_qube_day) == 0
    err = capsys.readouterr().err
    assert err == ('not a QUBE COUVIS_0002/DATA/D2002_198/EUV2002_198_03_26: '
                   'a SPECTRUM, not a QUBE\ndone: 1 not_qube\n')


def test_main_dry_run(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = str(_tree(tmp_path / 'src'))
    out = tmp_path / 'out'
    # A dry run uses the real worker, in this process, whatever --workers says.
    assert main([src, str(out), '--dry-run', '--workers', '4', '--volumes', '1']) == 0
    err = capsys.readouterr().err
    expected = out / 'COUVIS_0001' / 'DATA' / 'D2001_082' / 'FUV2001_082_03_25_geom.fits'
    assert f'planned COUVIS_0001/DATA/D2001_082/FUV2001_082_03_25 -> {expected}' in err
    assert err.endswith('done: 3 planned\n')
    assert not out.exists()


def test_main_bad_sources(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    src = str(_tree(tmp_path / 'src'))
    out = str(tmp_path / 'out')
    assert main([str(tmp_path / 'missing'), out]) == 2
    assert 'is not a directory' in capsys.readouterr().err
    assert main([src, out, '--volumes', '7']) == 2
    assert 'volumes not found' in capsys.readouterr().err
    assert main([src, out, '--volumes', 'x']) == 2
    assert "invalid volume specification 'x'" in capsys.readouterr().err

    empty = tmp_path / 'empty'
    empty.mkdir()
    assert main([str(empty), out]) == 0
    assert capsys.readouterr().err.endswith('done: no labels found\n')


def test_run_in_a_pool(tmp_path: Path) -> None:
    labels = [LabelFile(FCPath(f'/{v}/DATA/{d}/{p}.LBL'), v, d) for (v, d, p) in TREE]
    batches = list(day_batches(labels)) * 3        # more batches than the queue holds
    seen: list[str] = []
    counts = run(batches, tmp_path, workers=2, worker=fake_ok_day,
                 on_result=lambda result: seen.append(result.product_id))
    assert counts == {Status.WRITTEN: 12}
    assert sorted(seen) == sorted([p for (_, _, p) in TREE] * 3)

    counts = run(batches, tmp_path, workers=2, worker=fake_day, overwrite=True)
    assert counts == {Status.WRITTEN: 9, Status.ERROR: 3}

    with pytest.raises(RuntimeError, match='strict failure'):
        run(batches, tmp_path, workers=2, worker=fake_day, strict=True)


@pytest.mark.spice
def test_real_products(tmp_path: Path) -> None:
    # The Titan sample and a three-window FUV product, end to end, in two processes.
    sources = [('COUVIS_0042', 'D2013_047', 'EUV2013_047_09_33'),
               ('COUVIS_0001', 'D2001_001', 'FUV2001_001_02_12')]
    for (volume, day, product_id) in sources:
        directory = tmp_path / 'src' / volume / 'DATA' / day
        directory.mkdir(parents=True)
        shutil.copy(LABELS / f'{product_id}.LBL', directory)
    out = tmp_path / 'out'
    manifest = tmp_path / 'run.csv'
    argv = [str(tmp_path / 'src'), str(out), '--workers', '2', '--manifest',
            str(manifest)]
    assert main(argv) == 0

    with manifest.open(newline='') as f:
        rows = list(csv.DictReader(f))
    assert sorted((r['product_id'], r['window'], r['status']) for r in rows) == [
        ('EUV2013_047_09_33', '', 'written'),
        ('FUV2001_001_02_12', 'A', 'written'),
        ('FUV2001_001_02_12', 'B', 'written'),
        ('FUV2001_001_02_12', 'C', 'written')]
    titan = next(r for r in rows if r['product_id'] == 'EUV2013_047_09_33')
    assert titan['bodies'].split()[:2] == ['SATURN', 'TITAN']
    path = out / 'COUVIS_0042' / 'DATA' / 'D2013_047' / 'EUV2013_047_09_33_geom.fits'
    assert titan['path'] == str(path)
    with fits.open(path, checksum=True) as hdul:
        hdul.verify('exception')
        assert hdul[0].header['SRCLABEL'] == 'DATA/D2013_047/EUV2013_047_09_33.LBL'
        assert hdul[0].header['NZ'] == int(titan['nz'])

    # A second run skips everything. The three-window product is read to learn its
    # windows, so each window is skipped separately.
    assert main(argv) == 0
    with manifest.open(newline='') as f:
        rows = list(csv.DictReader(f))[4:]
    assert sorted((r['window'], r['status']) for r in rows) == [
        ('', 'skipped'), ('A', 'skipped'), ('B', 'skipped'), ('C', 'skipped')]
