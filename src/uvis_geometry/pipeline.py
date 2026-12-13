##########################################################################################
# uvis_geometry/pipeline.py
##########################################################################################
"""Turn one UVIS label into its geometry files, and report what happened.

:func:`process_label` reads a label, computes the geometry of each window and writes one
file per window, returning a :class:`Result` for each output. :func:`process_day` does
the same for a list of labels, normally one day directory, which is the unit of work
that the command-line driver hands to a worker process: the labels of one day need
mostly the same SPICE kernels, so a worker that keeps them loaded avoids reloading them.

Failures are recorded in the results, not raised, so that one bad product never stops a
run; with ``strict=True`` they are raised instead, for debugging.
"""

from __future__ import annotations

import dataclasses
import enum
import hashlib
import time
import traceback
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from .geometry import compute_geometry
from .products import NotAQubeError, load_product
from .walker import LabelFile, output_path
from .writer import write_geometry

__all__ = [
    'MANIFEST_FIELDS',
    'Result',
    'Status',
    'kernel_hash',
    'process_day',
    'process_label',
]

class Status(enum.StrEnum):
    """What happened to one output file."""

    #: The file was written.
    WRITTEN = 'written'
    #: The file already existed and was left alone.
    SKIPPED = 'skipped'
    #: The file would be written; nothing was computed (a dry run).
    PLANNED = 'planned'
    #: The product is not an EUV or FUV QUBE, so it has no geometry file.
    NOT_QUBE = 'not_qube'
    #: Reading the label, computing the geometry or writing the file failed.
    ERROR = 'error'


#: The columns of the manifest, in order: the fields of :class:`Result`.
MANIFEST_FIELDS = ('volume', 'day', 'product_id', 'window', 'path', 'status', 'reason',
                   'nz', 'nt', 'nyg', 'bodies', 'rings', 'elapsed', 'kernel_hash')


@dataclass(frozen=True)
class Result:
    """The outcome for one output file, which is one row of the manifest.

    A product that could not be read at all gets a single result with an empty
    `window`, as does a product skipped because its single-window file exists.

    Attributes:
        volume: The volume, such as ``'COUVIS_0040'``.
        day: The day directory, such as ``'D2012_242'``.
        product_id: The PDS3 product ID.
        window: The window letter; empty for a single window, or when unknown.
        path: The output file.
        status: What happened.
        reason: Why the file was not written, or an empty string.
        nz: The number of readouts, or 0 if not computed.
        nt: The number of time samples per readout, or 0 if not computed.
        nyg: The number of unbinned rows, or 0 if not computed.
        bodies: The bodies in SC_GEOM and BODY_GEOM, separated by spaces.
        rings: True if the rings are in view; None if not computed.
        elapsed: Seconds spent computing and writing this window.
        kernel_hash: :func:`kernel_hash` of the SPICE kernels the product used.
        details: The traceback of a failure, for the log; not in the manifest.
    """

    volume: str
    day: str
    product_id: str
    window: str
    path: str
    status: Status
    reason: str = ''
    nz: int = 0
    nt: int = 0
    nyg: int = 0
    bodies: str = ''
    rings: bool | None = None
    elapsed: float = 0.
    kernel_hash: str = ''
    details: str = ''

    def manifest_row(self) -> dict[str, str]:
        """The result as a row of the manifest, every value a string."""

        values = {name: getattr(self, name) for name in MANIFEST_FIELDS}
        values['status'] = str(self.status)
        values['rings'] = '' if self.rings is None else str(self.rings)
        values['elapsed'] = f'{self.elapsed:.2f}'
        return {name: str(value) for (name, value) in values.items()}


def kernel_hash(filenames: Iterable[str]) -> str:
    """A short hash identifying a set of SPICE kernels.

    Parameters:
        filenames: The kernel file names, in any order; directories are ignored.

    Returns:
        The first 12 hexadecimal digits of the SHA-256 of the sorted, distinct names.
    """

    names = sorted({Path(name).name for name in filenames})
    return hashlib.sha256('\n'.join(names).encode()).hexdigest()[:12]


def process_label(label: LabelFile, out_root: str | Path, *, overwrite: bool = False,
                  dry_run: bool = False, strict: bool = False) -> list[Result]:
    """Write the geometry files of one product.

    Parameters:
        label: The product's label.
        out_root: The root of the output tree.
        overwrite: True to replace files that already exist; False to skip them.
        dry_run: True to compute nothing and only report the planned output. The
            window count isn't known without reading the label, so the planned path is
            the single-window one.
        strict: True to raise any failure instead of recording it.

    Returns:
        One result per window, or a single result if the product could not be read,
        was skipped as a whole, or was a dry run.

    Raises:
        Exception: Any failure, but only if `strict` is True.
    """

    single = output_path(out_root, label)
    planned = Result(label.volume, label.day, label.product_id, '', str(single),
                     Status.PLANNED)
    if dry_run:
        return [planned]
    skipped = dataclasses.replace(planned, status=Status.SKIPPED, reason='exists')
    if single.exists() and not overwrite:
        return [skipped]

    try:
        products = load_product(label.path)
    except NotAQubeError as error:
        return [dataclasses.replace(planned, status=Status.NOT_QUBE, reason=str(error))]
    except Exception as error:
        if strict:
            raise
        return [_failure(planned, error)]

    results = []
    for product in products:
        window = product.window.suffix
        path = output_path(out_root, label, window)
        this = dataclasses.replace(planned, window=window, path=str(path))
        if path.exists() and not overwrite:
            results.append(dataclasses.replace(skipped, window=window, path=str(path)))
            continue
        try:
            start = time.perf_counter()
            geometry = compute_geometry(product)
            write_geometry(path, product, geometry, srclabel=label.relative_path)
            elapsed = time.perf_counter() - start
        except Exception as error:
            if strict:
                raise
            results.append(_failure(this, error))
            continue
        sampling = geometry.sampling
        kernels = product.host_obs.subfields.get('spice_kernels', [])
        results.append(dataclasses.replace(
            this, status=Status.WRITTEN, nz=sampling.nz, nt=sampling.nt,
            nyg=sampling.nyg, bodies=' '.join(geometry.selection.names),
            rings=geometry.rings, elapsed=elapsed, kernel_hash=kernel_hash(kernels)))
    return results


def _failure(planned: Result, error: Exception) -> Result:
    """The result for a failure, with the error as its reason and its traceback."""

    reason = f'{type(error).__name__}: {error}'.replace('\n', ' ')
    return dataclasses.replace(planned, status=Status.ERROR, reason=reason,
                               details=''.join(traceback.format_exception(error)))


def process_day(labels: Sequence[LabelFile], out_root: str | Path, *,
                overwrite: bool = False, dry_run: bool = False,
                strict: bool = False) -> list[Result]:
    """Write the geometry files of several products, normally one day directory.

    Parameters:
        labels: The labels, processed in order.
        out_root: As for :func:`process_label`.
        overwrite: As for :func:`process_label`.
        dry_run: As for :func:`process_label`.
        strict: As for :func:`process_label`.

    Returns:
        The results of every label, in order.
    """

    results = []
    for label in labels:
        results += process_label(label, out_root, overwrite=overwrite, dry_run=dry_run,
                                 strict=strict)
    return results
