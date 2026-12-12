##########################################################################################
# uvis_geometry/walker.py
##########################################################################################
"""Find the UVIS EUV and FUV labels in a tree of COUVIS volumes.

The tree is the PDS3 archive layout::

    <root>/COUVIS_nnnn/DATA/Dyyyy_ddd/{EUV,FUV}yyyy_ddd_hh_mm[_ss].LBL

The root can be a local directory or a URL such as
``https://pds-rings.seti.org/holdings/volumes/COUVIS_0xxx``; directories are listed
through :class:`filecache.FCPath`, which reads a web server's directory index pages.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from filecache import FCPath

__all__ = [
    'GEOMETRY_SUFFIX',
    'LabelFile',
    'WalkerError',
    'find_labels',
    'output_path',
    'parse_volumes',
]

#: The suffix appended to the product ID, after any window letter, in an output name.
GEOMETRY_SUFFIX = '_geom.fits'

_VOLUME = re.compile(r'COUVIS_(\d{4})')
_DAY = re.compile(r'D\d{4}_\d{3}')
_LABEL = re.compile(r'(?:EUV|FUV)\d{4}_\d{3}_\d{2}_\d{2}(?:_\d{2})?\.LBL')
_SPEC = re.compile(r'(?:COUVIS_)?(\d{1,4})(?:-(?:COUVIS_)?(\d{1,4}))?')


class WalkerError(ValueError):
    """A volume specification or directory is invalid."""


@dataclass(frozen=True)
class LabelFile:
    """One EUV or FUV label found in the archive.

    Attributes:
        path: The full path or URL of the label.
        volume: The volume name, such as ``'COUVIS_0040'``.
        day: The day directory, such as ``'D2012_242'``.
    """

    path: FCPath
    volume: str
    day: str

    @property
    def name(self) -> str:
        """The file name of the label, such as ``'EUV2012_242_00_39.LBL'``."""

        return self.path.name

    @property
    def product_id(self) -> str:
        """The PDS3 product ID, the label's name without ``.LBL``."""

        return self.name[:-4]

    @property
    def relative_path(self) -> str:
        """The path of the label relative to its volume root.

        For example ``'DATA/D2012_242/EUV2012_242_00_39.LBL'``.
        """

        return f'DATA/{self.day}/{self.name}'


def parse_volumes(specs: Iterable[str]) -> frozenset[str]:
    """The volume names selected by a list of volume specifications.

    Each specification is one volume or an inclusive range, with or without the
    ``COUVIS_`` prefix: ``'COUVIS_0040'``, ``'40'``, ``'0041-0045'`` or
    ``'COUVIS_0041-COUVIS_0045'``.

    Parameters:
        specs: The specifications.

    Returns:
        The selected volume names, such as ``{'COUVIS_0040', 'COUVIS_0041'}``.

    Raises:
        WalkerError: If a specification is not valid or a range is reversed.
    """

    volumes: set[str] = set()
    for spec in specs:
        match = _SPEC.fullmatch(spec.strip())
        if not match:
            raise WalkerError(f'invalid volume specification {spec!r}')
        first = int(match.group(1))
        last = int(match.group(2)) if match.group(2) else first
        if last < first:
            raise WalkerError(f'reversed volume range {spec!r}')
        volumes.update(f'COUVIS_{n:04d}' for n in range(first, last + 1))
    return frozenset(volumes)


def find_labels(root: str | Path | FCPath, volumes: Iterable[str] | None = None,
                ) -> Iterator[LabelFile]:
    """Yield every EUV and FUV label under a root directory, in a stable order.

    Volumes are visited in order of their names, then day directories, then labels.
    Only labels named like ``EUV2012_242_00_39.LBL`` or ``FUV2007_111_11_58_52.LBL``
    inside ``DATA/Dyyyy_ddd/`` are returned; anything else, including the HDAC and HSP
    products, is ignored.

    Parameters:
        root: The directory or URL that contains the ``COUVIS_nnnn`` volumes.
        volumes: The names of the volumes to visit, as :func:`parse_volumes` returns
            them; None to visit every volume.

    Yields:
        One :class:`LabelFile` per label.

    Raises:
        WalkerError: If `root` is not a directory, or if a requested volume is not in
            it.
    """

    root = FCPath(root)
    if not _is_dir(root):
        raise WalkerError(f'{root} is not a directory')

    found = {path.name: path for path in root.iterdir() if _VOLUME.fullmatch(path.name)}
    if volumes is not None:
        wanted = set(volumes)
        missing = sorted(wanted - set(found))
        if missing:
            raise WalkerError(f'volumes not found in {root}: {", ".join(missing)}')
        found = {name: found[name] for name in wanted}

    for volume in sorted(found):
        data = found[volume] / 'DATA'
        if not _is_dir(data):
            continue
        days = sorted((path for path in data.iterdir() if _DAY.fullmatch(path.name)),
                      key=lambda path: path.name)
        for day in days:
            labels = sorted(path.name for path in day.iterdir()
                            if _LABEL.fullmatch(path.name))
            for name in labels:
                yield LabelFile(day / name, volume, day.name)


def _is_dir(path: FCPath) -> bool:
    """True if the path is an existing directory; False if it is missing or a file."""

    try:
        return bool(path.is_dir())
    except FileNotFoundError:
        return False


def output_path(out_root: str | Path, label: LabelFile, suffix: str = '') -> Path:
    """The path of the geometry file written for one window of a product.

    The output tree mirrors the archive:
    ``<out_root>/COUVIS_nnnn/DATA/Dyyyy_ddd/<PRODUCT_ID>[A|B|C]_geom.fits``.

    Parameters:
        out_root: The root of the output tree.
        label: The source label.
        suffix: The window letter (``'A'``, ``'B'``, ...) of a product with more than
            one window; an empty string for a product with one window.

    Returns:
        The output file path.

    Raises:
        WalkerError: If `suffix` is not empty or a single capital letter.
    """

    if suffix and not (len(suffix) == 1 and 'A' <= suffix <= 'Z'):
        raise WalkerError(f'invalid window suffix {suffix!r}')
    name = f'{label.product_id}{suffix}{GEOMETRY_SUFFIX}'
    return Path(out_root) / label.volume / 'DATA' / label.day / name
