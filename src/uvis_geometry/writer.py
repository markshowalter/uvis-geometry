##########################################################################################
# uvis_geometry/writer.py
##########################################################################################
"""The FITS geometry file of one window: every HDU of the layout, with the geometry.

The file holds the ten HDUs of the layout proposal, in its order
(:data:`~uvis_geometry.schema.HDU_NAMES`):

* HDU 0, the primary HDU. Its header identifies the product and window and records the
  provenance (:func:`primary_header`). It has no data: the calibrated cube comes later.
* HDUs 1 to 3, RAW_COUNTS, CAL_FACTOR and BACKGROUND: image extensions with no data
  (:func:`science_hdu`).
* HDUs 4 to 7, SC_GEOM, BODY_GEOM, GENERAL_GEOM and RING_GEOM: binary tables laid out
  exactly as :mod:`uvis_geometry.schema` defines them. RING_GEOM has zero rows when no
  rings are in view, and its header keyword RINGS says which.
* HDU 8, KERNELS: an ASCII table of the SPICE kernels used.
* HDU 9, WAVELENGTH: an image extension with no data.

The primary header's PIPESTAT keyword is ``'GEOMETRY_ONLY'``, as in cubegenpy's
skeleton files, to say that the science arrays are still to be filled.

Files are written atomically (:func:`write_hdus`): to a temporary file beside the
target, which is read back and verified before it is renamed into place, so an
interrupted run never leaves a partial file under the final name.
"""

import datetime
import importlib.metadata
import os
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import julian
import numpy as np
from astropy.io import fits

from . import __version__, schema
from .general_geom import slit_angle
from .geometry import Geometry, Row
from .kernels import kernel_rows
from .products import KERNEL_OPTIONS, WindowObservation
from .ring_geom import RING_LIMIT

__all__ = [
    'WriterError',
    'geometry_hdus',
    'kernels_hdu',
    'primary_header',
    'science_hdu',
    'table_hdu',
    'write_geometry',
    'write_hdus',
]

_DTYPES = {
    schema.Kind.FLOAT32: np.float32,
    schema.Kind.FLOAT64: np.float64,
    schema.Kind.FLAG: np.uint8,
}


#: The value of the primary header's VERSION keyword.
FILE_VERSION = 1.0

# Label values that mean the value is unknown.
_UNKNOWN = {'', 'UNK', 'UNKNOWN', 'N/A', 'NULL'}


class WriterError(ValueError):
    """The tables do not match the schema."""


def primary_header(product: WindowObservation, geometry: Geometry, *, filename: str,
                   srclabel: str, date: datetime.datetime | None = None) -> fits.Header:
    """The header of the primary HDU.

    It holds the keywords of cubegenpy's workbook that need neither the counts nor the
    calibration, in the workbook's order, followed by our own keywords. The workbook
    keywords left out are listed in :data:`~uvis_geometry.schema.UNWRITTEN_KEYWORDS`.
    OBS_ID, MPHASE, OBS_SCLK, END_SCLK and SLITANGL are optional, and are left out
    when the label does not give them or, for SLITANGL, when the pointing is never
    defined.

    Parameters:
        product: The window.
        geometry: Its tables.
        filename: The name of the output file.
        srclabel: The path of the source label relative to its volume root, such as
            ``'DATA/D2012_242/EUV2012_242_00_39.LBL'``.
        date: The time the file is written, in UTC; None for now.

    Returns:
        The header, without the structural keywords that astropy adds.
    """

    window = product.window
    sampling = geometry.sampling
    subfields = product.host_obs.subfields
    label = subfields['label_dict']
    if date is None:
        date = datetime.datetime.now(datetime.UTC)
    (start_tai, stop_tai) = (julian.tai_from_iso(label['START_TIME']),
                             julian.tai_from_iso(label['STOP_TIME']))
    general = geometry.tables[schema.GENERAL_GEOM.extname][0]
    angle = slit_angle(general['RA'], general['DEC'])

    header = _Header()
    header['FILENAME'] = (filename, 'name of this file')
    header['PROD_ID'] = (label['PRODUCT_ID'], 'PDS3 PRODUCT_ID')
    header['DATE'] = (date.strftime('%Y-%m-%dT%H:%M:%S'), 'UTC time file was written')
    header['MISSION'] = ('Cassini', 'mission name')
    header['TELESCOP'] = ('Cassini', 'FITS equivalent of MISSION')
    header['INSTRUME'] = ('UVIS', 'instrument used to acquire data')
    header['VERSION'] = (FILE_VERSION, 'file version number')
    if _known(label.get('OBSERVATION_ID')):
        header['OBS_ID'] = (str(label['OBSERVATION_ID']), 'PDS3 OBSERVATION_ID')
    if _known(label.get('MISSION_PHASE_NAME')):
        header['MPHASE'] = (str(label['MISSION_PHASE_NAME']), 'mission phase')
    header['TARGET'] = (label['TARGET_NAME'], 'target name')
    header['OBJECT'] = (label['TARGET_NAME'], 'FITS equivalent of TARGET')
    header['OBS_ET'] = (julian.tdb_from_tai(start_tai),
                        'observation start, ephemeris seconds (J2000)')
    header['END_ET'] = (julian.tdb_from_tai(stop_tai),
                        'observation stop, ephemeris seconds (J2000)')
    header['OBS_UTC'] = (_utc(start_tai), 'observation start UTC')
    header['END_UTC'] = (_utc(stop_tai), 'observation stop UTC')
    if _known(label.get('SPACECRAFT_CLOCK_START_COUNT')):
        header['OBS_SCLK'] = (str(label['SPACECRAFT_CLOCK_START_COUNT']),
                              'spacecraft clock start count')
    if _known(label.get('SPACECRAFT_CLOCK_STOP_COUNT')):
        header['END_SCLK'] = (str(label['SPACECRAFT_CLOCK_STOP_COUNT']),
                              'spacecraft clock stop count')
    header['CHANNEL'] = (subfields['detector'], 'FUV or EUV channel')
    header['IMG_XMIN'] = (window.img_xmin, 'first spectral pixel of the window')
    header['IMG_XMAX'] = (window.img_xmax, 'last spectral pixel of the window')
    header['IMG_YMIN'] = (window.img_ymin, 'first spatial pixel (row) of the window')
    header['IMG_YMAX'] = (window.img_ymax, 'last spatial pixel (row) of the window')
    header['IMG_XBIN'] = (window.img_xbin, 'spectral binning (BAND_BIN)')
    header['IMG_YBIN'] = (window.img_ybin, 'spatial binning (LINE_BIN)')
    header['INT_TIME'] = (float(label['INTEGRATION_DURATION']),
                          'integration time in seconds')
    if angle is not None:
        header['SLITANGL'] = (round(angle, 3), 'slit +Y on sky, deg east of north')
    header['PIPESTAT'] = (schema.GEOMETRY_ONLY, 'science arrays not yet filled')
    header['NT_RULE'] = (sampling.nt_rule, 'rule that chose NT')

    header['WINDOW'] = (window.suffix, 'window suffix; blank for a single window')
    header['NWINDOWS'] = (window.count, 'number of windows in the product')
    header['NZ'] = (sampling.nz, 'number of readouts')
    header['NYG'] = (sampling.nyg, 'unbinned rows: IMG_YMAX - IMG_YMIN + 1')
    header['NT'] = (sampling.nt, 'time samples per readout')
    header['SMEAR'] = (round(float(sampling.smear), 4),
                       'median smear per readout, pixels; sets NT')
    header['MAXSMEAR'] = (round(float(sampling.max_smear), 4),
                          'largest smear per readout, pixels')
    header['KERNASOF'] = (KERNEL_OPTIONS['asof'], 'SPICE kernels as of this date')
    header['UVGEOVER'] = (__version__, 'uvis-geometry version')
    header['OOPSVER'] = (importlib.metadata.version('rms-oops'), 'rms-oops version')
    header['HOSTVER'] = (importlib.metadata.version('rms-host-cassini'),
                         'rms-host-cassini version')
    header['SRCLABEL'] = (srclabel, 'source label path in its volume')
    return fits.Header(header.cards)


def _known(value: Any) -> bool:
    """False if a label value is missing or is one of PDS3's unknown-value flags."""

    return value is not None and str(value).strip() not in _UNKNOWN


def _utc(tai: float) -> str:
    """A UTC time in ISO calendar format, to the millisecond, with no time zone."""

    return str(julian.iso_from_tai(tai, digits=3, ymd=True))


class _Header(fits.Header):
    """A header whose comments are shortened to fit their cards."""

    def __setitem__(self, key: Any, value: Any) -> None:
        if isinstance(value, tuple):
            (value, comment) = value
            room = 80 - len(fits.Card(key, value).image.rstrip()) - 3
            value = (value, comment[:max(room, 0)])
        super().__setitem__(key, value)


def _column_array(column: schema.Column, rows: Sequence[Row],
                  dims: Mapping[str, int]) -> np.ndarray:
    """One column of a binary table, as an array with one entry per row."""

    if column.kind is schema.Kind.CHAR:
        names = [row[column.name] for row in rows]
        for name in names:
            if not isinstance(name, str) or len(name) > column.width:
                raise WriterError(f'{column.name}: {name!r} is not a string of at most '
                                  f'{column.width} characters')
        return np.array(names, dtype=f'U{column.width}')

    shape = column.shape(dims)
    array = np.empty((len(rows),) + shape, dtype=_DTYPES[column.kind])
    for (k, row) in enumerate(rows):
        value = np.asarray(row[column.name])
        if value.shape != shape:
            raise WriterError(f'{column.name}: shape {value.shape} does not match '
                              f'{shape}')
        array[k] = value
    return array


def table_hdu(table: schema.Table, rows: Sequence[Row],
              dims: Mapping[str, int]) -> fits.BinTableHDU:
    """A binary-table HDU laid out as the schema defines it.

    Parameters:
        table: The table definition.
        rows: The rows, each mapping every column name to its value.
        dims: The sizes of the NYG, NZ and NT dimensions.

    Returns:
        The HDU, with EXTNAME, TUNITn, TDIMn and, for flag columns, TNULLn set.

    Raises:
        WriterError: If a row lacks a column or has one of the wrong shape.
    """

    for row in rows:
        if set(row) != set(table.names):
            raise WriterError(f'{table.extname}: row columns do not match the schema: '
                              f'{sorted(set(row) ^ set(table.names))}')

    columns = []
    for column in table.columns:
        kwargs: dict[str, Any] = {}
        if column.kind is schema.Kind.FLAG:
            kwargs['null'] = schema.FLAG_NULL
        columns.append(fits.Column(name=column.name, format=column.tform(dims),
                                   dim=column.tdim_string(dims), unit=column.unit,
                                   array=_column_array(column, rows, dims), **kwargs))
    native = fits.BinTableHDU.from_columns(columns, name=table.extname)
    return _big_endian(native, columns)


def _big_endian(hdu: fits.BinTableHDU, columns: Sequence[fits.Column],
                ) -> fits.BinTableHDU:
    """A copy of a binary-table HDU whose data are stored big-endian, as in the file.

    astropy builds tables in the machine's byte order, little-endian on every current
    platform, and when it writes them it swaps the bytes of each array element in a
    Python loop, twice if it also computes checksums: about a minute for a 150 MB file.
    Data that are already big-endian are written as they are, in well under a second.
    Building the HDU from big-endian data drops the units and nulls, and shortens a
    repeat count of 1 in TFORM (``'1E'`` to ``'E'``), so they are set again from
    `columns`.
    """

    data = hdu.data.astype(hdu.data.dtype.newbyteorder('>'))
    result = fits.BinTableHDU(data=data, name=hdu.name)
    for column in columns:
        result.columns[column.name].format = column.format
        if column.unit:
            result.columns[column.name].unit = column.unit
        if column.null is not None:
            result.columns[column.name].null = column.null
    return result


def science_hdu(definition: schema.ScienceHDU, header: fits.Header | None = None,
                ) -> fits.PrimaryHDU | fits.ImageHDU:
    """A science HDU with no data.

    Parameters:
        definition: The HDU's definition.
        header: For the primary HDU, the header from :func:`primary_header`.

    Returns:
        A primary HDU for HDU 0, otherwise an image extension named for the HDU. Its
        header carries the definition's keywords and a COMMENT card describing the
        array, which is to be filled later.
    """

    hdu: fits.PrimaryHDU | fits.ImageHDU
    if definition.index == 0:
        hdu = fits.PrimaryHDU(header=header)
    else:
        hdu = fits.ImageHDU(name=definition.extname)
    for (keyword, value, comment) in definition.keywords:
        hdu.header[keyword] = (value, comment)
    shape = ', '.join(definition.shape)
    hdu.header['COMMENT'] = f'{definition.description}, ({shape}); not yet filled'
    return hdu


def kernels_hdu(filenames: Sequence[str]) -> fits.TableHDU:
    """The KERNELS ASCII-table HDU.

    Parameters:
        filenames: The names of the SPICE kernels used, in load order.

    Returns:
        The HDU. Its columns are packed with no separators, as
        :meth:`schema.Table.ascii_layout` describes.
    """

    rows = kernel_rows(filenames)
    columns = []
    for column in schema.KERNELS.columns:
        array = np.array([row[column.name] for row in rows], dtype=f'U{column.width}')
        columns.append(fits.Column(name=column.name, format=f'A{column.width}',
                                   array=array))
    return fits.TableHDU.from_columns(columns, name=schema.KERNELS.extname)


def geometry_hdus(product: WindowObservation, geometry: Geometry, *, filename: str,
                  srclabel: str, date: datetime.datetime | None = None) -> fits.HDUList:
    """All the HDUs of one window's geometry file.

    Parameters:
        product: The window.
        geometry: Its tables, from :func:`~uvis_geometry.geometry.compute_geometry`.
        filename: The name of the output file.
        srclabel: The path of the source label relative to its volume root.
        date: The time the file is written, in UTC; None for now.

    Returns:
        The HDUs named in :data:`~uvis_geometry.schema.HDU_NAMES`, in that order. The
        science HDUs have no data.

    Raises:
        WriterError: If a table does not match the schema.
    """

    header = primary_header(product, geometry, filename=filename, srclabel=srclabel,
                            date=date)
    dims = geometry.sampling.dims
    hdus: dict[str, fits.PrimaryHDU | fits.ImageHDU | fits.BinTableHDU
               | fits.TableHDU] = {}
    for definition in schema.SCIENCE_HDUS:
        hdus[definition.extname] = science_hdu(definition, header)
    for table in schema.TABLES:
        if table is schema.KERNELS:
            hdus[table.extname] = kernels_hdu(product.host_obs.subfields['spice_kernels'])
            continue
        hdu = table_hdu(table, geometry.tables[table.extname], dims)
        if table is schema.RING_GEOM:
            hdu.header['RINGS'] = (geometry.rings,
                                   f'rings in view within {RING_LIMIT:.0f} km')
        hdus[table.extname] = hdu
    return fits.HDUList([hdus[name] for name in schema.HDU_NAMES])


def write_hdus(path: str | Path, hdus: fits.HDUList) -> Path:
    """Write a FITS file atomically.

    The HDUs are written, with CHECKSUM and DATASUM keywords, to a temporary file in
    the target's directory. That file is read back and verified, and then renamed to
    the target, replacing any file already there.

    Parameters:
        path: The output path. Missing directories are created.
        hdus: The HDUs.

    Returns:
        The output path.

    Raises:
        astropy.io.fits.VerifyError: If the file does not conform to the FITS
            standard; nothing is left at `path` or in the temporary file.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{path.name}.{uuid.uuid4().hex[:12]}.tmp')
    try:
        hdus.writeto(temporary, output_verify='exception', checksum=True)
        with fits.open(temporary, checksum=True) as written:
            written.verify('exception')
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path


def write_geometry(path: str | Path, product: WindowObservation, geometry: Geometry,
                   *, srclabel: str, date: datetime.datetime | None = None) -> Path:
    """Write the geometry file of one window.

    Parameters:
        path: The output path; its name is recorded as FILENAME.
        product: The window.
        geometry: Its tables.
        srclabel: The path of the source label relative to its volume root.
        date: The time the file is written, in UTC; None for now.

    Returns:
        The output path.

    Raises:
        WriterError: If a table does not match the schema.
        astropy.io.fits.VerifyError: If the file does not conform to the FITS standard.
    """

    hdus = geometry_hdus(product, geometry, filename=Path(path).name, srclabel=srclabel,
                         date=date)
    return write_hdus(path, hdus)
