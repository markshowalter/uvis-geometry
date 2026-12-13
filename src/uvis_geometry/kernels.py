##########################################################################################
# uvis_geometry/kernels.py
##########################################################################################
"""The rows of the KERNELS table: the SPICE kernels used for one product."""

from collections.abc import Iterable
from pathlib import PurePosixPath

from .schema import KERNELS

__all__ = [
    'KERNEL_TYPES',
    'KernelError',
    'kernel_rows',
    'kernel_type',
]

#: The KERNEL_TYPE of each SPICE kernel file extension.
KERNEL_TYPES = {
    'bc' : 'CK',
    'bpc': 'PCK',
    'bsp': 'SPK',
    'ti' : 'INST',
    'tf' : 'FK',
    'tls': 'LSK',
    'tpc': 'PCK',
    'tsc': 'SCLK',
}


class KernelError(ValueError):
    """A kernel name cannot be stored in the KERNELS table."""


def kernel_type(filename: str) -> str:
    """The kernel type of a SPICE kernel, from its file extension.

    Parameters:
        filename: The kernel's file name.

    Returns:
        One of the values of :data:`KERNEL_TYPES`.

    Raises:
        KernelError: If the extension is not one of :data:`KERNEL_TYPES`.
    """

    extension = PurePosixPath(filename).suffix.lstrip('.').lower()
    try:
        return KERNEL_TYPES[extension]
    except KeyError:
        raise KernelError(f'unknown SPICE kernel type: {filename}') from None


def kernel_rows(filenames: Iterable[str]) -> list[dict[str, str]]:
    """The rows of the KERNELS table.

    Parameters:
        filenames: The names, or paths, of the kernels, in the order they were loaded.
            Directories are dropped, and a repeated name is listed once.

    Returns:
        One row per kernel, mapping FILENAME and KERNEL_TYPE to their values.

    Raises:
        KernelError: If a kernel's type is unknown or its name is too long for the
            FILENAME column.
    """

    width = KERNELS.column('FILENAME').width
    rows = []
    seen = set()
    for filename in filenames:
        name = PurePosixPath(filename).name
        if name in seen:
            continue
        if len(name) > width:
            raise KernelError(f'kernel name longer than {width} characters: {name}')
        seen.add(name)
        rows.append({'FILENAME': name, 'KERNEL_TYPE': kernel_type(name)})
    return rows
