##########################################################################################
# tests/test_writer.py
##########################################################################################

import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from astropy.io import fits

import tests.toy_system as toy
from uvis_geometry import __version__, schema
from uvis_geometry.geometry import Geometry, compute_geometry
from uvis_geometry.products import load_product
from uvis_geometry.writer import (
    WriterError,
    geometry_hdus,
    primary_header,
    table_hdu,
    write_geometry,
    write_hdus,
)

LABELS = Path(__file__).parent / 'data' / 'labels'
SRCLABEL = f'DATA/D2099_001/{toy.PRODUCT_ID}.LBL'
DATE = datetime.datetime(2026, 12, 12, 1, 2, 3, 456789, tzinfo=datetime.UTC)


def _round_trip(geometry: Geometry, hdul: fits.HDUList) -> None:
    """The file's tables hold exactly the in-memory tables."""

    dims = geometry.sampling.dims
    for table in schema.TABLES[:-1]:
        hdu = hdul[table.extname]
        rows = geometry.tables[table.extname]
        assert hdu.header['NAXIS2'] == len(rows)
        assert hdu.header['TFIELDS'] == table.tfields
        for (n, column) in enumerate(table.columns, start=1):
            assert hdu.header[f'TTYPE{n}'] == column.name
            assert hdu.header[f'TFORM{n}'] == column.tform(dims)
            assert hdu.header.get(f'TDIM{n}') == column.tdim_string(dims)
            assert hdu.header.get(f'TUNIT{n}') == column.unit
            if column.kind is schema.Kind.FLAG:
                assert hdu.header[f'TNULL{n}'] == schema.FLAG_NULL
            else:
                assert f'TNULL{n}' not in hdu.header
            data = hdu.data[column.name]
            assert data.shape == (len(rows),) + column.shape(dims), column.name
            for (k, row) in enumerate(rows):
                if column.kind is schema.Kind.CHAR:
                    assert data[k] == row[column.name]
                else:
                    assert np.array_equal(data[k], row[column.name], equal_nan=True)


@pytest.mark.usefixtures('toy')
@pytest.mark.parametrize('elevation', [0., 30.])
def test_write_and_read_back(elevation: float, tmp_path: Path) -> None:
    product = toy.toy_product(elevation)
    geometry = compute_geometry(product)
    path = tmp_path / 'D2099_001' / f'{toy.PRODUCT_ID}_geom.fits'
    assert write_geometry(path, product, geometry, srclabel=SRCLABEL, date=DATE) == path
    assert sorted(p.name for p in path.parent.iterdir()) == [path.name]   # no temp file

    with fits.open(path, checksum=True) as hdul:
        hdul.verify('exception')
        assert [hdu.name for hdu in hdul] == [
            'PRIMARY', 'RAW_COUNTS', 'CAL_FACTOR', 'BACKGROUND', 'SC_GEOM', 'BODY_GEOM',
            'GENERAL_GEOM', 'RING_GEOM', 'KERNELS', 'WAVELENGTH']
        for hdu in hdul:
            assert 'CHECKSUM' in hdu.header
            assert 'DATASUM' in hdu.header

        for definition in schema.SCIENCE_HDUS:
            hdu = hdul[definition.index]
            assert hdu.name == definition.extname
            assert hdu.data is None
            assert hdu.header['NAXIS'] == 0
            assert definition.description in str(hdu.header['COMMENT'])
            for (keyword, literal, _) in definition.keywords:
                assert hdu.header[keyword] == literal
        assert isinstance(hdul['RAW_COUNTS'], fits.ImageHDU)
        assert hdul['WAVELENGTH'].header['BUNIT'] == 'Angstrom'

        primary = hdul[0]
        assert primary.data is None
        header = primary.header
        expected = {
            'FILENAME': path.name, 'PROD_ID': toy.PRODUCT_ID, 'WINDOW': '',
            'NWINDOWS': 1, 'CHANNEL': 'EUV', 'IMG_XMIN': 0, 'IMG_XMAX': 1023,
            'IMG_YMIN': 0, 'IMG_YMAX': 63, 'IMG_XBIN': 1, 'IMG_YBIN': 1, 'NZ': 4,
            'NYG': 64, 'NT': geometry.sampling.nt, 'NT_RULE': geometry.sampling.nt_rule,
            'KERNASOF': '2026-12-12', 'UVGEOVER': __version__,
            'SRCLABEL': SRCLABEL, 'DATE': '2026-12-12T01:02:03',
            'PIPESTAT': 'GEOMETRY_ONLY', 'MISSION': 'Cassini', 'TELESCOP': 'Cassini',
            'INSTRUME': 'UVIS', 'VERSION': 1.0, 'OBS_ID': '123456', 'MPHASE': 'XXM',
            'TARGET': 'SATURN', 'OBJECT': 'SATURN',
            'OBS_ET': 414279307.7041518,
            'END_ET': pytest.approx(414279347.7041518, abs=1.e-5),
            'OBS_UTC': '2013-02-16T09:34:00.519', 'END_UTC': '2013-02-16T09:34:40.519',
            'OBS_SCLK': '1/1739701703.128', 'END_SCLK': '1/1739701743.128',
            'INT_TIME': 10.,
        }
        for (key, value) in expected.items():
            assert header[key] == value, key
        assert 0. <= header['SLITANGL'] < 360.
        assert header['MAXSMEAR'] >= header['SMEAR'] >= 0.
        for key in ('OOPSVER', 'HOSTVER'):
            assert header[key]

        _round_trip(geometry, hdul)
        assert hdul['RING_GEOM'].header['RINGS'] is (elevation > 0.)
        assert (hdul['RING_GEOM'].header['NAXIS2'] == 1) is (elevation > 0.)

        kernels = hdul['KERNELS']
        assert kernels.header['XTENSION'] == 'TABLE'
        assert kernels.header['NAXIS1'] == 36
        assert (kernels.header['TBCOL1'], kernels.header['TBCOL2']) == (1, 33)
        assert list(kernels.data['FILENAME']) == list(toy.KERNELS)
        assert list(kernels.data['KERNEL_TYPE']) == ['LSK', 'SCLK', 'FK', 'SPK', 'CK']


@pytest.mark.usefixtures('toy')
def test_optional_keywords_can_be_left_out() -> None:
    label = dict(toy.LABEL, MISSION_PHASE_NAME='N/A', SPACECRAFT_CLOCK_START_COUNT='UNK',
                 SPACECRAFT_CLOCK_STOP_COUNT='UNK')
    del label['OBSERVATION_ID']
    product = toy.toy_product(30., label=label)
    geometry = compute_geometry(product)
    header = primary_header(product, geometry, filename='x.fits', srclabel=SRCLABEL)
    for key in ('OBS_ID', 'MPHASE', 'OBS_SCLK', 'END_SCLK'):
        assert key not in header
    assert 'SLITANGL' in header

    general = geometry.tables['GENERAL_GEOM'][0]
    general['RA'] = np.full_like(general['RA'], np.nan)
    header = primary_header(product, geometry, filename='x.fits', srclabel=SRCLABEL)
    assert 'SLITANGL' not in header


@pytest.mark.usefixtures('toy')
def test_write_replaces_an_existing_file(tmp_path: Path) -> None:
    product = toy.toy_product(30.)
    geometry = compute_geometry(product)
    path = tmp_path / 'out_geom.fits'
    path.write_text('old')
    write_geometry(path, product, geometry, srclabel=SRCLABEL)
    with fits.open(path) as hdul:
        date = datetime.datetime.fromisoformat(hdul[0].header['DATE'] + '+00:00')
    assert abs(datetime.datetime.now(datetime.UTC) - date).total_seconds() < 60.


def test_failed_write_leaves_nothing(tmp_path: Path) -> None:
    hdu = fits.PrimaryHDU()
    hdu.header.append(fits.Card.fromstring('BADVALUE= not a value'))
    path = tmp_path / 'bad_geom.fits'
    path.write_text('old')
    with pytest.raises(fits.VerifyError):
        write_hdus(path, fits.HDUList([hdu]))
    assert path.read_text() == 'old'
    assert sorted(p.name for p in tmp_path.iterdir()) == [path.name]


def test_long_comments_are_shortened(tmp_path: Path) -> None:
    from uvis_geometry.writer import _Header

    header = _Header()
    header['SRCLABEL'] = ('DATA/D2013_047/' + 'X' * 50, 'a comment that cannot fit')
    header['SHORT'] = (1, 'c' * 100)
    header['PLAIN'] = 2
    assert header.comments['SRCLABEL'] == ''
    assert header.comments['SHORT'] == 'c' * 47
    for card in header.cards:
        assert len(card.image) % 80 == 0


@pytest.mark.parametrize(('change', 'message'), [
    (lambda row: row.pop('LON'), 'do not match the schema'),
    (lambda row: row.update(EXTRA=1.), 'do not match the schema'),
    (lambda row: row.update(LON=np.zeros((3, 4, 64, 4))), 'shape'),
    (lambda row: row.update(NAME='A_VERY_LONG_NAME'), 'at most 12'),
    (lambda row: row.update(NAME=7), 'at most 12'),
])
def test_rows_must_match_the_schema(change: object, message: str) -> None:
    dims = {'NYG': 64, 'NZ': 4, 'NT': 3}
    row: dict[str, Any] = {column.name: np.zeros(column.shape(dims))
                           for column in schema.BODY_GEOM.columns}
    row['NAME'] = 'SATURN'
    hdu = table_hdu(schema.BODY_GEOM, [row], dims)
    # Big-endian already, so astropy writes it without its slow byte swap.
    assert hdu.data.dtype == hdu.data.dtype.newbyteorder('>')
    change(row)                                           # type: ignore[operator]
    with pytest.raises(WriterError, match=message):
        table_hdu(schema.BODY_GEOM, [row], dims)


@pytest.mark.spice
def test_write_titan_sample(tmp_path: Path) -> None:
    (product,) = load_product(LABELS / 'EUV2013_047_09_33.LBL')
    geometry = compute_geometry(product)
    hdul = geometry_hdus(product, geometry, filename='EUV2013_047_09_33_geom.fits',
                         srclabel='DATA/D2013_047/EUV2013_047_09_33.LBL')
    path = write_hdus(tmp_path / 'EUV2013_047_09_33_geom.fits', hdul)
    with fits.open(path, checksum=True) as written:
        written.verify('exception')
        header = written[0].header
        assert header['PROD_ID'] == 'EUV2013_047_09_33'
        assert header['CHANNEL'] == 'EUV'
        assert header['OBS_ET'] == 414279307.7041518
        assert header['END_ET'] == 414287227.7041537      # SPICE's utc2et
        assert header['OBS_UTC'] == '2013-02-16T09:34:00.519'
        assert header['OBS_ID'] == '155146'
        assert 'END_SCLK' not in header                 # UNK in the label
        assert 0. <= header['SLITANGL'] < 360.
        assert (header['NZ'], header['NYG']) == (33, header['IMG_YMAX'] -
                                                 header['IMG_YMIN'] + 1)
        assert list(written['SC_GEOM'].data['NAME']) == ['SATURN', 'TITAN']
        names = list(written['KERNELS'].data['FILENAME'])
        assert names == product.host_obs.subfields['spice_kernels']
        assert '13043_13048ra.bc' in names
        _round_trip(geometry, written)
