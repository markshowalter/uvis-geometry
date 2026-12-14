##########################################################################################
# uvis_geometry/schema.py
##########################################################################################
"""Definitions of every HDU, geometry table and column written by uvis-geometry.

This module is the single source of truth for the layout of the output files. They
hold all ten HDUs of the UVIS FITS layout proposal (Showalter, v2, 12 Aug 2026), in its
order (:data:`HDU_NAMES`). The science HDUs (:data:`SCIENCE_HDUS`: the primary array,
RAW_COUNTS, CAL_FACTOR, BACKGROUND and WAVELENGTH) need the counts and the calibration,
so they are written without data, to be filled when cubegenpy merges the files into
its products. The geometry HDUs are the SC_GEOM, BODY_GEOM, GENERAL_GEOM, RING_GEOM and
KERNELS tables, laid out as the proposal defines them and as amended by the team's later
decisions:

* Flag columns are 1-byte unsigned integers holding 0 or 1, with 255 as the declared
  null (``TNULLn``), not FITS logicals.
* RAM_LONGITUDE, RAM_LAT_CENTRIC and RAM_LAT_GRAPHIC are dropped from SC_GEOM.
* Spacecraft position and velocity are given in the J2000 frame.
* Backplanes sample every detector row of the window, unbinned (dimension ``NYG``).
* RING_GEOM has zero rows when no rings are in view.

Dimension tokens in a column's ``tdim`` are given in **FITS order**, fastest-varying
axis first, exactly as the proposal and the cubegenpy data-definition workbook write
them:

* ``'5'``: the pixel center plus its four corners, in the order of
  :data:`~uvis_geometry.sampling.PIXEL_POINTS`.
* ``'NYG'``: the unbinned detector rows of the window, IMG_YMIN through IMG_YMAX. This
  differs from ``NY``, the binned slit axis of the science arrays.
* ``'NZ'``: the readouts (integrations).
* ``'NT'``: the time sub-samples within one integration (at least 3).

NumPy arrays use the reverse order, so a cell with TDIM ``(5,NYG,NZ,NT)`` holds an
array of shape ``(NT, NZ, NYG, 5)``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum

__all__ = [
    'BODY_GEOM',
    'DIMENSIONS',
    'FLAG_NULL',
    'GENERAL_GEOM',
    'GEOMETRY_ONLY',
    'HDU_NAMES',
    'KERNELS',
    'RING_GEOM',
    'SCIENCE_HDUS',
    'SC_GEOM',
    'TABLES',
    'UNWRITTEN_KEYWORDS',
    'Column',
    'Kind',
    'RowMode',
    'SchemaError',
    'ScienceHDU',
    'Table',
    'table',
]

#: The tokens that may appear in a column's ``tdim``, in FITS order.
DIMENSIONS = ('5', 'NYG', 'NZ', 'NT')

#: The null value of every flag column, declared with ``TNULLn``.
FLAG_NULL = 255


class SchemaError(ValueError):
    """A dimension or table name is missing or invalid."""


class Kind(Enum):
    """The storage type of a column.

    Each value is the type's code letter in a FITS binary-table ``TFORM``.
    """

    FLOAT32 = 'E'
    FLOAT64 = 'D'
    FLAG = 'B'
    CHAR = 'A'


class RowMode(Enum):
    """How many rows a table holds."""

    #: One row per selected body; Saturn and the named target are always included.
    PER_BODY = 'per_body'
    #: Exactly one row.
    SINGLETON = 'singleton'
    #: One row, or zero rows when no rings are in view.
    SINGLETON_OR_EMPTY = 'singleton_or_empty'
    #: One row per SPICE kernel.
    PER_KERNEL = 'per_kernel'


@dataclass(frozen=True)
class Column:
    """One column of a geometry table.

    Attributes:
        name: The column name (``TTYPE``).
        kind: The storage type.
        tdim: The shape of one cell in FITS order, as dimension tokens; empty for a
            scalar cell.
        unit: The physical unit (``TUNIT``), or None if the column has no unit.
        minimum: The smallest valid value, or None if there is no lower limit.
        maximum: The largest valid value, or None if there is no upper limit.
        description: A one-line definition of the quantity.
        width: The number of characters, for a CHAR column only.
    """

    name: str
    kind: Kind
    tdim: tuple[str, ...] = ()
    unit: str | None = None
    minimum: float | None = None
    maximum: float | None = None
    description: str = ''
    width: int = 0

    def __post_init__(self) -> None:
        for token in self.tdim:
            if token not in DIMENSIONS:
                raise SchemaError(f'unknown dimension {token!r} in column {self.name}')
        if (self.kind is Kind.CHAR) != (self.width > 0):
            raise SchemaError(f'column {self.name}: width must be positive for CHAR '
                              'columns and zero otherwise')
        if self.kind is Kind.CHAR and self.tdim:
            raise SchemaError(f'CHAR column {self.name} cannot be array-valued')

    @property
    def null(self) -> float | int | None:
        """The value that marks an undefined element.

        NaN for floating-point columns, :data:`FLAG_NULL` for flag columns, and None
        for character columns, which have no null.
        """

        if self.kind in (Kind.FLOAT32, Kind.FLOAT64):
            return math.nan
        if self.kind is Kind.FLAG:
            return FLAG_NULL
        return None

    def fits_shape(self, dims: Mapping[str, int]) -> tuple[int, ...]:
        """The cell shape in FITS order (fastest-varying axis first).

        Parameters:
            dims: The size of every dimension token in :attr:`tdim`, except ``'5'``,
                which is fixed.

        Returns:
            The size of each axis, in FITS order; empty for a scalar cell.

        Raises:
            SchemaError: If a dimension is missing or is not a positive integer.
        """

        return tuple(_dimension_size(token, dims) for token in self.tdim)

    def shape(self, dims: Mapping[str, int]) -> tuple[int, ...]:
        """The cell shape as a NumPy array shape, the reverse of the FITS order.

        Parameters:
            dims: The size of every dimension token in :attr:`tdim`, except ``'5'``.

        Returns:
            The NumPy shape of one cell; empty for a scalar cell.

        Raises:
            SchemaError: If a dimension is missing or is not a positive integer.
        """

        return self.fits_shape(dims)[::-1]

    def repeat(self, dims: Mapping[str, int]) -> int:
        """The number of elements in one cell (the repeat count of ``TFORM``).

        Parameters:
            dims: The size of every dimension token in :attr:`tdim`, except ``'5'``.

        Returns:
            The product of the cell dimensions, the width of a CHAR column, or 1 for a
            scalar.

        Raises:
            SchemaError: If a dimension is missing or is not a positive integer.
        """

        if self.kind is Kind.CHAR:
            return self.width
        return math.prod(self.fits_shape(dims))

    def tform(self, dims: Mapping[str, int]) -> str:
        """The binary-table ``TFORM`` value, such as ``'960E'`` or ``'12A'``.

        Parameters:
            dims: The size of every dimension token in :attr:`tdim`, except ``'5'``.

        Returns:
            The repeat count followed by the type code letter.

        Raises:
            SchemaError: If a dimension is missing or is not a positive integer.
        """

        return f'{self.repeat(dims)}{self.kind.value}'

    def tdim_string(self, dims: Mapping[str, int]) -> str | None:
        """The ``TDIMn`` value, such as ``'(5,32,6,3)'``.

        Parameters:
            dims: The size of every dimension token in :attr:`tdim`, except ``'5'``.

        Returns:
            The FITS-order cell shape in parentheses, or None for a scalar or CHAR
            column, which has no ``TDIMn`` keyword.

        Raises:
            SchemaError: If a dimension is missing or is not a positive integer.
        """

        if not self.tdim:
            return None
        return '(' + ','.join(str(n) for n in self.fits_shape(dims)) + ')'


@dataclass(frozen=True)
class Table:
    """One geometry table (HDU).

    Attributes:
        extname: The extension name (``EXTNAME``).
        xtension: ``'BINTABLE'`` for a binary table or ``'TABLE'`` for an ASCII table.
        row_mode: How many rows the table holds.
        columns: The columns, in file order.
        description: A one-line description of the table.
    """

    extname: str
    xtension: str
    row_mode: RowMode
    columns: tuple[Column, ...]
    description: str = ''

    def __post_init__(self) -> None:
        if self.xtension not in ('BINTABLE', 'TABLE'):
            raise SchemaError(f'invalid xtension {self.xtension!r} for {self.extname}')
        names = [column.name for column in self.columns]
        if len(set(names)) != len(names):
            raise SchemaError(f'duplicate column names in {self.extname}')

    @property
    def tfields(self) -> int:
        """The number of columns (``TFIELDS``)."""

        return len(self.columns)

    @property
    def names(self) -> tuple[str, ...]:
        """The column names, in file order."""

        return tuple(column.name for column in self.columns)

    def column(self, name: str) -> Column:
        """The column with the given name.

        Parameters:
            name: The column name (``TTYPE``).

        Returns:
            The matching column.

        Raises:
            SchemaError: If the table has no column of that name.
        """

        for column in self.columns:
            if column.name == name:
                return column
        raise SchemaError(f'{self.extname} has no column {name!r}')

    def ascii_layout(self) -> tuple[tuple[int, int], ...]:
        """The starting byte and width of each column of an ASCII table.

        Columns are packed with no separators or record terminators, as the FITS
        standard requires: the first starts at byte 1 (``TBCOL1 = 1``) and each next
        column starts right after the previous one ends.

        Returns:
            One ``(tbcol, width)`` pair per column; the row length (``NAXIS1``) is the
            sum of the widths.

        Raises:
            SchemaError: If this is not an ASCII table.
        """

        if self.xtension != 'TABLE':
            raise SchemaError(f'{self.extname} is not an ASCII table')
        layout = []
        tbcol = 1
        for column in self.columns:
            layout.append((tbcol, column.width))
            tbcol += column.width
        return tuple(layout)


def _dimension_size(token: str, dims: Mapping[str, int]) -> int:
    """The size of one dimension token.

    Parameters:
        token: A dimension token from :data:`DIMENSIONS`.
        dims: The sizes of the variable dimensions.

    Returns:
        The size of the dimension.

    Raises:
        SchemaError: If the dimension is missing or is not a positive integer.
    """

    if token == '5':
        return 5
    try:
        size = dims[token]
    except KeyError:
        raise SchemaError(f'dimension {token} is not given') from None
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise SchemaError(f'dimension {token} must be a positive integer, got {size!r}')
    return size


##########################################################################################
# Table definitions
##########################################################################################

_TS = ('NZ', 'NT')                  # one value per time sample
_BP = ('5', 'NYG', 'NZ', 'NT')      # one value per pixel point and time sample

_F32 = Kind.FLOAT32
_FLAG = Kind.FLAG


def _name(description: str) -> Column:
    return Column('NAME', Kind.CHAR, width=12, description=description)


#: Spacecraft and body-center geometry, one row per body. Nothing here depends on the
#: slit axis.
SC_GEOM = Table('SC_GEOM', 'BINTABLE', RowMode.PER_BODY, (
    _name('Name of the body to which the values in this row apply.'),
    Column('SUB_SC_LAT_CENTRIC', _F32, _TS, 'deg', -90, 90,
           'Planetocentric sub-spacecraft latitude.'),
    Column('SUB_SC_LAT_GRAPHIC', _F32, _TS, 'deg', -90, 90,
           'Planetographic sub-spacecraft latitude.'),
    Column('SUB_SC_LON', _F32, _TS, 'deg', 0, 360,
           'Sub-spacecraft IAU longitude, west.'),
    Column('SUB_SOLAR_LAT_CENTRIC', _F32, _TS, 'deg', -90, 90,
           'Planetocentric sub-solar latitude.'),
    Column('SUB_SOLAR_LAT_GRAPHIC', _F32, _TS, 'deg', -90, 90,
           'Planetographic sub-solar latitude.'),
    Column('SUB_SOLAR_LON', _F32, _TS, 'deg', 0, 360,
           'Sub-solar IAU longitude, west.'),
    Column('SC_ALTITUDE', _F32, _TS, 'km', 0, None,
           'Distance from the body surface to the spacecraft.'),
    Column('VEL_X_SC_RATE', _F32, _TS, 'km/s', None, None,
           'Spacecraft velocity relative to the body center, J2000 X component.'),
    Column('VEL_Y_SC_RATE', _F32, _TS, 'km/s', None, None,
           'Spacecraft velocity relative to the body center, J2000 Y component.'),
    Column('VEL_Z_SC_RATE', _F32, _TS, 'km/s', None, None,
           'Spacecraft velocity relative to the body center, J2000 Z component.'),
    Column('VX_SC', _F32, _TS, 'km', None, None,
           'Spacecraft position relative to the body center, J2000 X component.'),
    Column('VY_SC', _F32, _TS, 'km', None, None,
           'Spacecraft position relative to the body center, J2000 Y component.'),
    Column('VZ_SC', _F32, _TS, 'km', None, None,
           'Spacecraft position relative to the body center, J2000 Z component.'),
    Column('CENTER_RA', _F32, _TS, 'deg', 0, 360,
           'Direction to the body center, J2000, corrected for stellar aberration.'),
    Column('CENTER_DEC', _F32, _TS, 'deg', -90, 90,
           'Direction to the body center, J2000, corrected for stellar aberration.'),
    Column('CENTER_PHASE_ANGLE', _F32, _TS, 'deg', 0, 180,
           'Phase angle at the body center.'),
    Column('SUB_SC_LOCAL_TIME', _F32, _TS, 'hour', 0, 24,
           'Local time in hours at the sub-spacecraft longitude.'),
    Column('PROJECTED_DIAMETER', _F32, (), 'pixel', None, None,
           'Equatorial diameter in detector pixels at the midtime of the observation.'),
    Column('CENTER_Y', _F32, (), 'pixel', None, None,
           'Detector row of the body center when the slit sweeps across it; 0 is the '
           'center of the first detector row.'),
    Column('CENTER_Z', _F32, (), 'pixel', None, None,
           'Readout index of the body center at the time given by CENTER_Y; 0 is the '
           'middle of the first time step.'),
    Column('FULLY_INSIDE_FLAG', _FLAG, (), None, 0, 1,
           '1 if the body disk falls fully inside the slit and was swept completely.'),
), 'Spacecraft and body-center geometry; one row per body.')

#: Spatial backplanes, one row per body.
BODY_GEOM = Table('BODY_GEOM', 'BINTABLE', RowMode.PER_BODY, (
    _name('Name of the body to which the backplanes in this row apply.'),
    Column('LAT_CENTRIC', _F32, _BP, 'deg', -90, 90, 'Planetocentric latitude.'),
    Column('LAT_GRAPHIC', _F32, _BP, 'deg', -90, 90, 'Planetographic latitude.'),
    Column('LON', _F32, _BP, 'deg', 0, 360, 'IAU west longitude.'),
    Column('SOLAR_HOUR_ANGLE', _F32, _BP, 'deg', 0, 360,
           '0 at the antisolar longitude, 180 at the sub-solar longitude.'),
    Column('LOCAL_TIME', _F32, _BP, 'hour', 0, 24, 'Local time.'),
    Column('EMISSION_ANGLE', _F32, _BP, 'deg', 0, 90, 'Emission angle.'),
    Column('INCIDENCE_ANGLE', _F32, _BP, 'deg', 0, 180,
           'Incidence angle; above 90 is the dark face.'),
    Column('PHASE_ANGLE', _F32, _BP, 'deg', 0, 180, 'Phase angle.'),
    Column('DISTANCE', _F32, _BP, 'km', 0, None,
           'Distance from the spacecraft to the surface intercept point.'),
    Column('RAYHEIGHT', _F32, _BP, 'km', 0, None,
           'Distance from the surface to the point on the line of sight where it meets '
           'a surface normal.'),
    Column('RING_SHADOW_FLAG', _FLAG, _BP, None, 0, 1,
           '1 if this point on the body is shadowed by the main (A, B or C) rings.'),
    Column('BEHIND_RING_FLAG', _FLAG, _BP, None, 0, 1,
           '1 if this point on the body is behind the main rings.'),
), 'Spatial backplanes for each body.')

#: Backplanes that do not depend on any body.
GENERAL_GEOM = Table('GENERAL_GEOM', 'BINTABLE', RowMode.SINGLETON, (
    Column('TIME_ET', Kind.FLOAT64, _TS, 's', None, None,
           'SPICE ephemeris time, in double precision.'),
    Column('RA', _F32, _BP, 'deg', 0, 360, 'Right ascension, J2000.'),
    Column('DEC', _F32, _BP, 'deg', -90, 90, 'Declination, J2000.'),
), 'Body-independent backplanes: TIME_ET, RA and DEC.')

#: Ring-plane backplanes; zero rows when no rings are in view.
RING_GEOM = Table('RING_GEOM', 'BINTABLE', RowMode.SINGLETON_OR_EMPTY, (
    Column('RING_RADIUS', _F32, _BP, 'km', 0, None, 'Ring-plane radius.'),
    Column('RING_LONGITUDE', _F32, _BP, 'deg', 0, 360, 'Ring-plane longitude.'),
    Column('RING_AZIMUTH', _F32, _BP, 'deg', 0, 360,
           'Formerly PHI: 90 at the receding (right) ansa, 270 at the approaching (left) '
           'ansa.'),
    Column('RING_HOUR_ANGLE', _F32, _BP, 'deg', 0, 360, 'Ring hour angle.'),
    Column('RING_INTERCEPT_DISTANCE', _F32, _BP, 'km', 0, None,
           'Distance from the spacecraft to the ring intercept point.'),
    Column('RING_EMISSION', _F32, _BP, 'deg', 0, 90,
           'Ring emission angle; always 90 or less.'),
    Column('RING_INCIDENCE', _F32, _BP, 'deg', 0, 180,
           'Ring incidence angle; above 90 always refers to the unlit face.'),
    Column('SOLAR_ELEVATION', _F32, _BP, 'deg', -90, 90,
           'Solar elevation; positive on the north side of the rings.'),
    Column('SC_ELEVATION', _F32, _BP, 'deg', -90, 90,
           'Spacecraft elevation; positive on the north side of the rings.'),
    Column('RING_PHASE_ANGLE', _F32, _BP, 'deg', 0, 180, 'Ring phase angle.'),
    Column('IN_SATURN_SHADOW', _FLAG, _BP, None, 0, 1,
           '1 if this ring point is shadowed by Saturn.'),
    Column('IN_FRONT_OF_SATURN', _FLAG, _BP, None, 0, 1,
           '1 if this ring point is in front of Saturn.'),
    Column('EDGE_ON_RADIUS', _F32, _BP, 'km', 0, None,
           "Minimum distance from the line of sight to Saturn's rotation axis; only "
           'within 5 degrees of the ring plane.'),
    Column('EDGE_ON_ELEVATION', _F32, _BP, 'km', None, None,
           'Distance from the ring plane to the line of sight at EDGE_ON_RADIUS; '
           'positive north; only within 5 degrees of the ring plane.'),
), 'Ring-plane backplanes; zero rows when no rings are in view.')

#: The SPICE kernels used, as an ASCII table.
KERNELS = Table('KERNELS', 'TABLE', RowMode.PER_KERNEL, (
    Column('FILENAME', Kind.CHAR, width=32, description='SPICE kernel file name.'),
    Column('KERNEL_TYPE', Kind.CHAR, width=4,
           description='Kernel type: SPK, CK, PCK, FK, INST, LSK or SCLK.'),
), 'SPICE kernels used to compute the geometry.')

#: The geometry tables, in file order (HDUs 4 through 8 of an output file).
TABLES = (SC_GEOM, BODY_GEOM, GENERAL_GEOM, RING_GEOM, KERNELS)

#: The value of the primary header's PIPESTAT keyword in our files: the geometry is
#: complete and the science arrays are not yet filled.
GEOMETRY_ONLY = 'GEOMETRY_ONLY'


@dataclass(frozen=True)
class ScienceHDU:
    """An image HDU of the layout that holds science data, which we write empty.

    Attributes:
        index: The HDU's position in the file.
        extname: The extension name; ``'PRIMARY'`` for HDU 0.
        shape: The array shape in FITS order once the data are filled, as dimension
            tokens (``'NX'``, ``'NY'``, ``'NZ'``). Recorded for reference only: the HDU
            is written with no data.
        description: A one-line description, written as a COMMENT card.
        keywords: Header keywords that do not depend on the data, as
            (keyword, value, comment).
    """

    index: int
    extname: str
    shape: tuple[str, ...]
    description: str
    keywords: tuple[tuple[str, str, str], ...] = ()


#: The science HDUs, which uvis-geometry writes with no data.
SCIENCE_HDUS = (
    ScienceHDU(0, 'PRIMARY', ('NX', 'NY', 'NZ'), 'Calibrated data array'),
    ScienceHDU(1, 'RAW_COUNTS', ('NX', 'NY', 'NZ'), 'Raw data array'),
    ScienceHDU(2, 'CAL_FACTOR', ('NX', 'NY'), 'Calibration matrix'),
    ScienceHDU(3, 'BACKGROUND', ('NX', 'NY'), 'Background array',
               (('BUNIT', 'count/s', 'physical unit of the background array'),)),
    ScienceHDU(9, 'WAVELENGTH', ('NX',), 'Center wavelengths of the spectral samples',
               (('BUNIT', 'Angstrom', 'physical unit of the wavelengths'),)),
)


#: The primary-header keywords of cubegenpy's workbook that uvis-geometry does not
#: write. The wavelength range and the data unit come with the calibrated array, and no
#: source of the orbit number is available.
UNWRITTEN_KEYWORDS = ('ORBNUM', 'WAVEMIN', 'WAVEMAX', 'WAVESTEP', 'BUNIT')


def _hdu_names() -> tuple[str, ...]:
    names: list[str] = [tbl.extname for tbl in TABLES]
    for hdu in SCIENCE_HDUS:
        names.insert(hdu.index, hdu.extname)
    return tuple(names)


#: The extension names of every HDU of an output file, in file order.
HDU_NAMES = _hdu_names()


def table(extname: str) -> Table:
    """The geometry table with the given extension name.

    Parameters:
        extname: The extension name, such as ``'SC_GEOM'``.

    Returns:
        The matching table.

    Raises:
        SchemaError: If no table has that name.
    """

    for tbl in TABLES:
        if tbl.extname == extname:
            return tbl
    raise SchemaError(f'unknown table {extname!r}')
