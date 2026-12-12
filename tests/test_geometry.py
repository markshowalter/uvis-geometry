##########################################################################################
# tests/test_geometry.py
##########################################################################################

from pathlib import Path

import numpy as np
import pytest

import tests.toy_system as toy
from uvis_geometry import schema
from uvis_geometry.geometry import Geometry, compute_geometry, empty_row
from uvis_geometry.products import load_product

LABELS = Path(__file__).parent / 'data' / 'labels'
DTYPES = {'E': np.float32, 'D': np.float64, 'B': np.uint8}


def test_empty_row() -> None:
    dims = {'NYG': 4, 'NZ': 3, 'NT': 3}
    row = empty_row(schema.BODY_GEOM, dims)
    assert 'NAME' not in row
    assert row['LAT_CENTRIC'].shape == (3, 3, 4, 5)
    assert row['LAT_CENTRIC'].dtype == np.float32
    assert np.all(np.isnan(row['LAT_CENTRIC']))
    assert row['RING_SHADOW_FLAG'].dtype == np.uint8
    assert np.all(row['RING_SHADOW_FLAG'] == schema.FLAG_NULL)
    general = empty_row(schema.GENERAL_GEOM, dims)
    assert general['TIME_ET'].dtype == np.float64
    assert general['TIME_ET'].shape == (3, 3)
    sc = empty_row(schema.SC_GEOM, dims)
    assert 'PROJECTED_DIAMETER' not in sc                # scalars are left out


def _check_tables(geometry: Geometry) -> None:
    """Every table row has exactly the schema's columns, with the right shapes."""

    dims = geometry.sampling.dims
    for (extname, rows) in geometry.tables.items():
        table = schema.table(extname)
        for row in rows:
            assert list(row) == list(table.names) or set(row) == set(table.names)
            for column in table.columns:
                value = row[column.name]
                if column.kind is schema.Kind.CHAR:
                    assert isinstance(value, str)
                    continue
                assert np.shape(value) == column.shape(dims), (extname, column.name)
                dtype = DTYPES[column.kind.value]
                assert np.asarray(value).dtype == dtype, (extname, column.name)


@pytest.mark.usefixtures('toy')
def test_compute_geometry_edge_on() -> None:
    progress: list[tuple[int, ...]] = []
    geometry = compute_geometry(toy.toy_product(0.), max_points=2 * 3 * 64 * 5,
                                progress=lambda *args: progress.append(args))
    assert progress == [(1, 2), (2, 2)]
    assert geometry.selection.names == ('SATURN', 'BIGMOON')
    assert not geometry.rings
    assert geometry.tables['RING_GEOM'] == []
    assert [row['NAME'] for row in geometry.tables['SC_GEOM']] == ['SATURN', 'BIGMOON']
    assert [row['NAME'] for row in geometry.tables['BODY_GEOM']] == ['SATURN', 'BIGMOON']
    assert len(geometry.tables['GENERAL_GEOM']) == 1
    _check_tables(geometry)


@pytest.mark.usefixtures('toy')
def test_compute_geometry_chunking_changes_nothing() -> None:
    whole = compute_geometry(toy.toy_product(30.))
    parts = compute_geometry(toy.toy_product(30.), max_points=1)
    assert whole.rings
    assert parts.rings
    for extname in ('BODY_GEOM', 'GENERAL_GEOM', 'RING_GEOM'):
        for (a, b) in zip(whole.tables[extname], parts.tables[extname], strict=True):
            for key in a:
                if key == 'NAME':
                    assert a[key] == b[key]
                else:
                    assert np.array_equal(a[key], b[key], equal_nan=True), (extname, key)


@pytest.mark.usefixtures('toy')
def test_compute_geometry_skips_bodies_out_of_a_chunk() -> None:
    # A window of 4 rows at the top of the slit, far north of BIGMOON's disk (rows 30
    # to 34): its surface columns stay empty but RAYHEIGHT is filled.
    geometry = compute_geometry(toy.toy_product(0., ymin=56, ymax=59), nt=3)
    assert geometry.selection.names == ('SATURN',)
    geometry = compute_geometry(toy.toy_product(0., target='BIGMOON', ymin=56, ymax=59))
    (_, moon) = geometry.tables['BODY_GEOM']
    assert moon['NAME'] == 'BIGMOON'
    assert np.all(np.isnan(moon['LAT_CENTRIC']))
    assert np.all(moon['RAYHEIGHT'] > 0.)
    _check_tables(geometry)


##########################################################################################
# With the real host and SPICE
##########################################################################################

def _in_range(column: schema.Column, values: np.ndarray) -> bool:
    values = np.asarray(values, dtype=float)
    if column.kind is schema.Kind.FLAG:
        return set(np.unique(values)) <= {0., 1., float(schema.FLAG_NULL)}
    finite = values[np.isfinite(values)]
    low = -np.inf if column.minimum is None else column.minimum - 1.e-3
    high = np.inf if column.maximum is None else column.maximum + 1.e-3
    return bool(np.all((finite >= low) & (finite <= high)))


@pytest.mark.spice
@pytest.mark.parametrize(('name', 'bodies', 'rings'), [
    ('EUV2013_047_09_33', ('SATURN', 'TITAN'), False),
    ('EUV2012_242_00_39', ('SATURN',), True),
])
def test_compute_geometry_with_spice(name: str, bodies: tuple[str, ...],
                                     rings: bool) -> None:
    (product,) = load_product(LABELS / f'{name}.LBL')
    geometry = compute_geometry(product)
    assert geometry.selection.names == bodies
    assert geometry.rings is rings
    _check_tables(geometry)
    for (extname, rows) in geometry.tables.items():
        table = schema.table(extname)
        for row in rows:
            for column in table.columns:
                if column.kind is not schema.Kind.CHAR:
                    assert _in_range(column, row[column.name]), (extname, column.name)

    for row in geometry.tables['BODY_GEOM']:
        hour = row['SOLAR_HOUR_ANGLE'] / np.float32(15.)
        assert np.array_equal(row['LOCAL_TIME'], hour, equal_nan=True)
    for row in geometry.tables['SC_GEOM']:
        assert np.all(row['SC_ALTITUDE'] > 0.)

    if rings:
        (row,) = geometry.tables['RING_GEOM']
        meets = ~np.isnan(row['RING_RADIUS'])
        sc_elev = row['SC_ELEVATION'][meets]
        sun_elev = row['SOLAR_ELEVATION'][meets]
        # Emission and incidence are measured from the normal on the observed face.
        assert np.abs(sc_elev) == pytest.approx(90. - row['RING_EMISSION'][meets],
                                                abs=1.e-3)
        unlit = np.sign(sc_elev) != np.sign(sun_elev)
        assert np.array_equal(row['RING_INCIDENCE'][meets] > 90., unlit)
        assert np.abs(sun_elev) == pytest.approx(
            np.abs(90. - row['RING_INCIDENCE'][meets]), abs=1.e-3)
        assert np.any(row['IN_FRONT_OF_SATURN'] == 1)
        assert np.any(row['IN_SATURN_SHADOW'] == 1)


@pytest.mark.spice
def test_titan_sample_values() -> None:
    (product,) = load_product(LABELS / 'EUV2013_047_09_33.LBL')
    geometry = compute_geometry(product)
    (_, titan) = geometry.tables['SC_GEOM']
    assert titan['NAME'] == 'TITAN'
    assert titan['PROJECTED_DIAMETER'] == pytest.approx(17.2, abs=0.1)
    assert titan['CENTER_Y'] == pytest.approx(25.9, abs=0.1)
    assert titan['CENTER_Z'] == pytest.approx(3.1, abs=0.1)
    assert np.nanmean(titan['CENTER_PHASE_ANGLE']) == pytest.approx(116.8, abs=0.1)
