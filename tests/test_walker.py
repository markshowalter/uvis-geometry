##########################################################################################
# tests/test_walker.py
##########################################################################################

from pathlib import Path

import pytest

from uvis_geometry.walker import (
    LabelFile,
    WalkerError,
    find_labels,
    output_path,
    parse_volumes,
)


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('')


@pytest.fixture
def archive(tmp_path: Path) -> Path:
    root = tmp_path / 'COUVIS_0xxx'
    for rel in [
        'COUVIS_0040/DATA/D2012_242/FUV2012_242_00_39.LBL',
        'COUVIS_0040/DATA/D2012_242/EUV2012_242_00_39.LBL',
        'COUVIS_0040/DATA/D2012_242/EUV2012_242_00_39.DAT',
        'COUVIS_0040/DATA/D2012_242/HDAC2012_242_00_39.LBL',
        'COUVIS_0040/DATA/D2012_242/HSP2012_242_00_39.LBL',
        'COUVIS_0040/DATA/D2012_183/EUV2012_183_10_00_42.LBL',
        'COUVIS_0040/DATA/README.TXT',
        'COUVIS_0040/INDEX/INDEX.LBL',
        'COUVIS_0040/DATA/NOT_A_DAY/EUV2012_183_10_00.LBL',
        'COUVIS_0002/DATA/D2001_001/FUV2001_001_02_12.LBL',
        'COUVIS_0003/CATALOG/MISSION.CAT',
        'COUVIS_0xxx_v1/DATA/D2001_001/FUV2001_001_02_12.LBL',
    ]:
        _touch(root / rel)
    (root / 'COUVIS_0003').mkdir(exist_ok=True)
    return root


def test_parse_volumes() -> None:
    assert parse_volumes([]) == frozenset()
    assert parse_volumes(['COUVIS_0040']) == {'COUVIS_0040'}
    assert parse_volumes(['40', ' 0002 ']) == {'COUVIS_0040', 'COUVIS_0002'}
    assert parse_volumes(['0041-0043']) == {'COUVIS_0041', 'COUVIS_0042', 'COUVIS_0043'}
    assert parse_volumes(['COUVIS_0059-COUVIS_0060', '59']) == {'COUVIS_0059',
                                                                'COUVIS_0060'}


@pytest.mark.parametrize('spec', ['', 'COUVIS', 'COUVIS_00400', '40-', 'a-b', '1,2'])
def test_parse_volumes_rejects_invalid(spec: str) -> None:
    with pytest.raises(WalkerError, match='invalid volume'):
        parse_volumes([spec])


def test_parse_volumes_rejects_reversed() -> None:
    with pytest.raises(WalkerError, match='reversed'):
        parse_volumes(['45-41'])


def test_find_labels_order_and_filtering(archive: Path) -> None:
    found = list(find_labels(archive))
    assert [(f.volume, f.day, f.name) for f in found] == [
        ('COUVIS_0002', 'D2001_001', 'FUV2001_001_02_12.LBL'),
        ('COUVIS_0040', 'D2012_183', 'EUV2012_183_10_00_42.LBL'),
        ('COUVIS_0040', 'D2012_242', 'EUV2012_242_00_39.LBL'),
        ('COUVIS_0040', 'D2012_242', 'FUV2012_242_00_39.LBL'),
    ]
    label = found[2]
    assert label.product_id == 'EUV2012_242_00_39'
    assert label.relative_path == 'DATA/D2012_242/EUV2012_242_00_39.LBL'
    assert str(label.path) == str(
        archive / 'COUVIS_0040/DATA/D2012_242/EUV2012_242_00_39.LBL')


def test_find_labels_selected_volumes(archive: Path) -> None:
    found = list(find_labels(str(archive), parse_volumes(['2', '3'])))
    assert [f.name for f in found] == ['FUV2001_001_02_12.LBL']


def test_find_labels_missing_volume(archive: Path) -> None:
    with pytest.raises(WalkerError, match='COUVIS_0041, COUVIS_0042'):
        list(find_labels(archive, parse_volumes(['40-42'])))


def test_find_labels_missing_root(tmp_path: Path) -> None:
    with pytest.raises(WalkerError, match='not a directory'):
        list(find_labels(tmp_path / 'nowhere'))


def test_output_path(archive: Path, tmp_path: Path) -> None:
    label = next(f for f in find_labels(archive) if f.day == 'D2012_242')
    assert isinstance(label, LabelFile)
    out = tmp_path / 'out'
    assert output_path(out, label) == (
        out / 'COUVIS_0040/DATA/D2012_242/EUV2012_242_00_39_geom.fits')
    assert output_path(str(out), label, 'B') == (
        out / 'COUVIS_0040/DATA/D2012_242/EUV2012_242_00_39B_geom.fits')
    for bad in ('a', 'AB', '1'):
        with pytest.raises(WalkerError, match='suffix'):
            output_path(out, label, bad)
