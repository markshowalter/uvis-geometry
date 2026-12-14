##########################################################################################
# tests/test_workbook.py
##########################################################################################
"""Check the schema against cubegenpy's data-definition workbook.

The workbook still follows the layout memo; the schema follows the team's later
decisions. This test fails if the two drift apart in any other way.
"""

from pathlib import Path
from typing import Any

import pytest

import tests.toy_system as toy
from uvis_geometry.geometry import compute_geometry
from uvis_geometry.schema import (
    HDU_NAMES,
    SCIENCE_HDUS,
    TABLES,
    UNWRITTEN_KEYWORDS,
    Kind,
)
from uvis_geometry.writer import primary_header

openpyxl = pytest.importorskip('openpyxl')

WORKBOOK = Path(__file__).parent / 'data' / 'cubegenpy' / 'UVIS_data_definition_v0.5.xlsx'

# Columns the workbook has that the schema drops on purpose.
DROPPED = {('SC_GEOM', 'RAM_LONGITUDE'), ('SC_GEOM', 'RAM_LAT_CENTRIC'),
           ('SC_GEOM', 'RAM_LAT_GRAPHIC')}

# Workbook data types, and what the schema uses instead where they differ.
KIND_OF = {'float32': Kind.FLOAT32, 'float64': Kind.FLOAT64, 'char4': Kind.CHAR,
           'char12': Kind.CHAR, 'char32': Kind.CHAR,
           'logical': Kind.FLAG}    # decided: flags are 1-byte 0/1, not FITS logical


# Science-HDU keywords that describe the data, which we do not write.
DATA_KEYWORDS = {('RAW_COUNTS', 'BLANK'), ('RAW_COUNTS', 'RAWWIDEN')}


def _sheet(name: str) -> list[dict[str, Any]]:
    book = openpyxl.load_workbook(WORKBOOK, read_only=True, data_only=True)
    rows = book[name].iter_rows(values_only=True)
    header = next(rows)
    return [dict(zip(header, row, strict=True)) for row in rows if any(row)]


def _workbook_columns() -> list[dict[str, Any]]:
    return _sheet('columns')


def test_workbook_hdus() -> None:
    rows = _sheet('hdus')
    assert [row['hdu_index'] for row in rows] == list(range(len(HDU_NAMES)))
    assert tuple(row['extname'] for row in rows) == HDU_NAMES

    for hdu in SCIENCE_HDUS:
        row = rows[hdu.index]
        assert row['extname'] == hdu.extname
        assert row['xtension'] == ('PRIMARY_IMAGE' if hdu.index == 0 else 'IMAGE')
        assert tuple(row['shape'].split(',')) == hdu.shape, hdu.extname


def test_workbook_science_keywords() -> None:
    expected = {(row['extname'], row['keyword']): row['source']
                for row in _sheet('hdu_keywords')}
    ours = {(hdu.extname, keyword): f'literal:{value}'
            for hdu in SCIENCE_HDUS for (keyword, value, _) in hdu.keywords}
    for key in DATA_KEYWORDS:
        del expected[key]
    assert ours == expected


def test_workbook_differs_only_as_decided() -> None:
    expected: dict[str, list[dict[str, Any]]] = {}
    for row in _workbook_columns():
        if (row['extname'], row['ttype']) not in DROPPED:
            expected.setdefault(row['extname'], []).append(row)

    assert list(expected) == [t.extname for t in TABLES]

    for tbl in TABLES:
        rows = expected[tbl.extname]
        assert [r['ttype'] for r in rows] == list(tbl.names), tbl.extname
        for (row, column) in zip(rows, tbl.columns, strict=True):
            where = f'{tbl.extname}.{column.name}'
            assert KIND_OF[row['data_type']] is column.kind, where
            if column.kind is Kind.CHAR:
                assert row['data_type'] == f'char{column.width}', where
            tdim = tuple(row['tdim'].split(',')) if row['tdim'] else ()
            assert tdim == column.tdim, where
            assert row['tunit'] == column.unit, where
            assert row['min_value'] == column.minimum, where
            assert row['max_value'] == column.maximum, where


@pytest.mark.usefixtures('toy')
def test_workbook_primary_keywords() -> None:
    rows = sorted(_sheet('header_keywords'), key=lambda row: row['order'])
    expected = [row['keyword'] for row in rows
                if row['keyword'] not in UNWRITTEN_KEYWORDS]
    assert set(UNWRITTEN_KEYWORDS) <= {row['keyword'] for row in rows}

    product = toy.toy_product(30.)
    header = primary_header(product, compute_geometry(product), filename='x.fits',
                            srclabel='DATA/x.LBL')
    # The workbook's keywords come first, in its order; ours follow.
    assert list(header)[:len(expected)] == expected

    for row in rows:
        source = row['source']
        if row['keyword'] in header and source.startswith('literal:'):
            value = header[row['keyword']]
            assert str(value) == source.removeprefix('literal:'), row['keyword']
