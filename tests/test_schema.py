##########################################################################################
# tests/test_schema.py
##########################################################################################

import math

import numpy as np
import pytest
from astropy.io import fits

from uvis_geometry import schema
from uvis_geometry.schema import (
    BODY_GEOM,
    DIMENSIONS,
    FLAG_NULL,
    GENERAL_GEOM,
    KERNELS,
    RING_GEOM,
    SC_GEOM,
    TABLES,
    Column,
    Kind,
    RowMode,
    SchemaError,
    Table,
)

DIMS = {'NYG': 32, 'NZ': 6, 'NT': 3}


def test_table_order_and_field_counts() -> None:
    assert [t.extname for t in TABLES] == ['SC_GEOM', 'BODY_GEOM', 'GENERAL_GEOM',
                                          'RING_GEOM', 'KERNELS']
    assert [t.tfields for t in TABLES] == [22, 13, 3, 14, 2]


def test_row_modes() -> None:
    assert SC_GEOM.row_mode is RowMode.PER_BODY
    assert BODY_GEOM.row_mode is RowMode.PER_BODY
    assert GENERAL_GEOM.row_mode is RowMode.SINGLETON
    assert RING_GEOM.row_mode is RowMode.SINGLETON_OR_EMPTY
    assert KERNELS.row_mode is RowMode.PER_KERNEL


def test_ram_columns_are_dropped() -> None:
    for name in SC_GEOM.names:
        assert not name.startswith('RAM_')


def test_flag_columns() -> None:
    flags = [(t.extname, c.name) for t in TABLES for c in t.columns
             if c.kind is Kind.FLAG]
    assert flags == [('SC_GEOM', 'FULLY_INSIDE_FLAG'),
                     ('BODY_GEOM', 'RING_SHADOW_FLAG'),
                     ('BODY_GEOM', 'BEHIND_RING_FLAG'),
                     ('RING_GEOM', 'IN_SATURN_SHADOW'),
                     ('RING_GEOM', 'IN_FRONT_OF_SATURN')]
    for extname, name in flags:
        column = schema.table(extname).column(name)
        assert column.null == FLAG_NULL == 255
        assert (column.minimum, column.maximum) == (0, 1)
        assert column.unit is None


def test_only_time_et_is_double() -> None:
    doubles = [c.name for t in TABLES for c in t.columns if c.kind is Kind.FLOAT64]
    assert doubles == ['TIME_ET']


def test_position_and_velocity_are_j2000() -> None:
    for name in ('VX_SC', 'VY_SC', 'VZ_SC', 'VEL_X_SC_RATE', 'VEL_Y_SC_RATE',
                 'VEL_Z_SC_RATE'):
        assert 'J2000' in SC_GEOM.column(name).description


def test_every_column_is_well_formed() -> None:
    for tbl in TABLES:
        for column in tbl.columns:
            assert column.name.isupper()
            assert len(column.name) <= 68
            assert column.description.endswith('.')
            assert set(column.tdim) <= set(DIMENSIONS)
            if column.minimum is not None and column.maximum is not None:
                assert column.minimum < column.maximum


def test_backplanes_use_the_unbinned_slit_axis() -> None:
    for tbl in (BODY_GEOM, GENERAL_GEOM, RING_GEOM):
        for column in tbl.columns:
            if len(column.tdim) == 4:
                assert column.tdim == ('5', 'NYG', 'NZ', 'NT')


def test_shapes_and_tforms() -> None:
    lat = BODY_GEOM.column('LAT_CENTRIC')
    assert lat.fits_shape(DIMS) == (5, 32, 6, 3)
    assert lat.shape(DIMS) == (3, 6, 32, 5)
    assert lat.repeat(DIMS) == 2880
    assert lat.tform(DIMS) == '2880E'
    assert lat.tdim_string(DIMS) == '(5,32,6,3)'

    time_et = GENERAL_GEOM.column('TIME_ET')
    assert time_et.shape(DIMS) == (3, 6)
    assert time_et.tform(DIMS) == '18D'
    assert time_et.tdim_string(DIMS) == '(6,3)'

    flag = SC_GEOM.column('FULLY_INSIDE_FLAG')
    assert flag.shape({}) == ()
    assert flag.tform({}) == '1B'
    assert flag.tdim_string({}) is None

    name = SC_GEOM.column('NAME')
    assert name.tform({}) == '12A'
    assert name.tdim_string({}) is None
    assert name.null is None

    assert math.isnan(lat.null)  # type: ignore[arg-type]


def test_missing_or_invalid_dimensions() -> None:
    lat = BODY_GEOM.column('LAT_CENTRIC')
    with pytest.raises(SchemaError, match='NYG is not given'):
        lat.shape({'NZ': 6, 'NT': 3})
    for bad in (0, -1, 2.5, True):
        with pytest.raises(SchemaError, match='positive integer'):
            lat.shape({'NYG': bad, 'NZ': 6, 'NT': 3})  # type: ignore[dict-item]


def test_invalid_column_definitions() -> None:
    with pytest.raises(SchemaError, match='unknown dimension'):
        Column('X', Kind.FLOAT32, ('NX',))
    with pytest.raises(SchemaError, match='width'):
        Column('X', Kind.CHAR)
    with pytest.raises(SchemaError, match='width'):
        Column('X', Kind.FLOAT32, width=3)
    with pytest.raises(SchemaError, match='array-valued'):
        Column('X', Kind.CHAR, ('NZ',), width=3)


def test_invalid_table_definitions() -> None:
    column = Column('X', Kind.FLOAT32)
    with pytest.raises(SchemaError, match='invalid xtension'):
        Table('T', 'IMAGE', RowMode.SINGLETON, (column,))
    with pytest.raises(SchemaError, match='duplicate'):
        Table('T', 'BINTABLE', RowMode.SINGLETON, (column, column))


def test_lookup_errors() -> None:
    assert schema.table('RING_GEOM') is RING_GEOM
    with pytest.raises(SchemaError, match='unknown table'):
        schema.table('TIME')
    with pytest.raises(SchemaError, match='no column'):
        SC_GEOM.column('RAM_LONGITUDE')
    with pytest.raises(SchemaError, match='not an ASCII table'):
        SC_GEOM.ascii_layout()


def test_kernels_ascii_layout() -> None:
    # Conforming layout per Aye's reply: no quotes or CR/LF, NAXIS1 = 36.
    assert KERNELS.xtension == 'TABLE'
    assert KERNELS.ascii_layout() == ((1, 32), (33, 4))
    assert sum(width for (_, width) in KERNELS.ascii_layout()) == 36


def _bintable(tbl: Table, nrows: int) -> fits.BinTableHDU:
    """A BinTableHDU built from the schema, the way the writer will build it."""
    columns = []
    for column in tbl.columns:
        kwargs = {}
        if column.kind is Kind.FLAG:
            kwargs['null'] = FLAG_NULL
        if column.kind is Kind.CHAR:
            array = np.array(['SATURN'] * nrows, dtype=f'U{column.width}')
        else:
            dtype = {Kind.FLOAT32: 'f4', Kind.FLOAT64: 'f8', Kind.FLAG: 'u1'}[column.kind]
            array = np.zeros((nrows,) + column.shape(DIMS), dtype=dtype)
        columns.append(fits.Column(name=column.name, format=column.tform(DIMS),
                                   dim=column.tdim_string(DIMS), unit=column.unit,
                                   array=array, **kwargs))
    return fits.BinTableHDU.from_columns(columns, name=tbl.extname)


@pytest.mark.parametrize('tbl', [SC_GEOM, BODY_GEOM, GENERAL_GEOM, RING_GEOM],
                         ids=lambda t: t.extname)
@pytest.mark.parametrize('nrows', [0, 1, 2])
def test_bintables_round_trip_through_fits(tbl: Table, nrows: int,
                                           tmp_path: pytest.TempPathFactory) -> None:
    path = tmp_path / 'table.fits'  # type: ignore[operator]
    hdu = _bintable(tbl, nrows)
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    with fits.open(path) as hdul:
        hdul.verify('exception')
        back = hdul[tbl.extname]
        assert back.header['TFIELDS'] == tbl.tfields
        assert back.header['NAXIS2'] == nrows
        for (n, column) in enumerate(tbl.columns, start=1):
            assert back.header[f'TTYPE{n}'] == column.name
            assert back.header[f'TFORM{n}'] == column.tform(DIMS)
            if column.tdim:
                assert back.header[f'TDIM{n}'] == column.tdim_string(DIMS)
                assert back.data[column.name].shape == (nrows,) + column.shape(DIMS)
            if column.kind is Kind.FLAG:
                assert back.header[f'TNULL{n}'] == FLAG_NULL


def test_kernels_ascii_table_round_trips_through_fits(
        tmp_path: pytest.TempPathFactory) -> None:
    path = tmp_path / 'kernels.fits'  # type: ignore[operator]
    names = np.array(['130321R_SCPSE_13038_13063.bsp', 'naif0012.tls'])
    types = np.array(['SPK', 'LSK'])
    columns = [fits.Column(name=c.name, format=f'A{c.width}', array=a)
               for (c, a) in zip(KERNELS.columns, (names, types), strict=True)]
    hdu = fits.TableHDU.from_columns(columns, name='KERNELS')
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path)
    with fits.open(path) as hdul:
        hdul.verify('exception')
        header = hdul['KERNELS'].header
        assert header['XTENSION'] == 'TABLE'
        assert header['NAXIS1'] == 36
        assert (header['TBCOL1'], header['TBCOL2']) == (1, 33)
        assert list(hdul['KERNELS'].data['FILENAME']) == list(names)
