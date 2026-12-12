##########################################################################################
# uvis_geometry/geometry.py
##########################################################################################
"""The geometry tables of one window, computed in memory.

:func:`compute_geometry` chooses the bodies, then fills SC_GEOM, BODY_GEOM,
GENERAL_GEOM and RING_GEOM, processing the readouts in chunks so that memory stays
bounded. KERNELS and the file itself are written elsewhere.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import schema
from .bodies import Selection, center_backplane, select_bodies
from .body_geom import body_geom_chunk
from .general_geom import general_geom_chunk, time_et
from .products import WindowObservation
from .ring_geom import ring_geom_chunk, rings_in_view
from .sampling import MAX_POINTS_PER_CHUNK, Sampling
from .sc_geom import sc_geom_row

__all__ = ['Geometry', 'compute_geometry', 'empty_row']

#: One table row: column name to value (a NumPy array for array-valued columns).
Row = dict[str, Any]


def empty_row(table: schema.Table, dims: dict[str, int]) -> Row:
    """A row with every array-valued column allocated and set to its null value.

    Parameters:
        table: The table.
        dims: The dimension sizes, from :attr:`Sampling.dims`.

    Returns:
        The row; CHAR and scalar columns are left out.
    """

    row: Row = {}
    for column in table.columns:
        if column.kind is schema.Kind.CHAR or not column.tdim:
            continue
        dtype = {'E': 'float32', 'D': 'float64', 'B': 'uint8'}[column.kind.value]
        row[column.name] = np.full(column.shape(dims), column.null, dtype=dtype)
    return row


@dataclass(frozen=True)
class Geometry:
    """The geometry tables of one window.

    Attributes:
        sampling: The sampling of the window.
        selection: The bodies chosen, and why the others were left out.
        tables: The rows of SC_GEOM, BODY_GEOM, GENERAL_GEOM and RING_GEOM, keyed by
            extension name. RING_GEOM has no rows when the rings are not in view.
        rings: True if the rings are in view.
    """

    sampling: Sampling
    selection: Selection
    tables: dict[str, list[Row]]
    rings: bool


def compute_geometry(product: WindowObservation, *, nt: int | None = None,
                     max_points: int = MAX_POINTS_PER_CHUNK,
                     progress: Callable[[int, int], None] | None = None) -> Geometry:
    """Compute the geometry tables of one window.

    Parameters:
        product: The window's observations, from :func:`~uvis_geometry.products.
            load_product`.
        nt: The number of time samples per integration; None to apply the NT rule.
        max_points: The largest number of sample points in one chunk of readouts.
        progress: A function called after each chunk with the number of chunks done
            and the total.

    Returns:
        The tables.
    """

    sampling = Sampling.for_observation(product.obs, nt=nt)
    dims = sampling.dims
    selection = select_bodies(sampling, product.obs.subfields.get('target'))

    center = center_backplane(sampling)
    sc_rows = [sc_geom_row(track, sampling, product.window, center)
               for track in selection.tracks]

    general = empty_row(schema.GENERAL_GEOM, dims)
    general['TIME_ET'] = time_et(sampling)
    body_rows = [dict(NAME=name, **empty_row(schema.BODY_GEOM, dims))
                 for name in selection.names]
    ring_row = empty_row(schema.RING_GEOM, dims)

    # First pass: are the rings in view at all? If not, RING_GEOM has no row and none
    # of its (costly) columns need computing.
    chunks = list(sampling.chunks(max_points))
    rings = any(rings_in_view(sampling.backplane(zslice), sampling, zslice)
                for zslice in chunks)

    for (done, zslice) in enumerate(chunks, start=1):
        backplane = sampling.backplane(zslice)
        for (key, values) in general_geom_chunk(backplane, sampling, zslice).items():
            general[key][:, zslice] = values
        for (track, row) in zip(selection.tracks, body_rows, strict=True):
            surface = track.in_view(sampling, zslice)
            for (key, values) in body_geom_chunk(backplane, track.name, sampling, zslice,
                                                 surface=surface).items():
                row[key][:, zslice] = values
        if rings:
            for (key, values) in ring_geom_chunk(backplane, sampling, zslice).items():
                ring_row[key][:, zslice] = values
        if progress is not None:
            progress(done, len(chunks))

    tables = {
        'SC_GEOM': sc_rows,
        'BODY_GEOM': body_rows,
        'GENERAL_GEOM': [general],
        'RING_GEOM': [ring_row] if rings else [],
    }
    return Geometry(sampling, selection, tables, rings)
