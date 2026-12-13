##########################################################################################
# uvis_geometry/cli.py
##########################################################################################
"""The ``uvis-geometry`` command: write geometry files for a tree of COUVIS volumes.

::

    uvis-geometry SRC_ROOT OUT_ROOT [--volumes COUVIS_0040 0041-0045]
                  [--workers N] [--skip-existing | --overwrite] [--dry-run]
                  [--limit N] [--manifest run.csv] [--strict] [--log run.log]
                  [-v | -q]

The labels under ``SRC_ROOT`` (a directory or a URL) are processed one day directory at
a time, by ``--workers`` processes; SPICE isn't thread-safe, so the work is split by
process, not thread. Files are written to the mirrored tree under ``OUT_ROOT`` (see
:func:`~uvis_geometry.walker.output_path`).

Existing files are skipped unless ``--overwrite`` is given, so an interrupted run can be
resumed by running it again. A failed product is logged and recorded in the manifest,
and the run goes on; ``--strict`` stops at the first failure instead. The exit status is
0 if nothing failed, 1 if some product failed, and 2 for an invalid command line or
source tree.
"""

from __future__ import annotations

import argparse
import collections
import csv
import itertools
import logging
import multiprocessing
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ProcessPoolExecutor, wait
from pathlib import Path
from typing import TextIO

from . import __version__
from .pipeline import MANIFEST_FIELDS, Result, Status, process_day
from .walker import LabelFile, WalkerError, find_labels, parse_volumes

__all__ = ['Manifest', 'day_batches', 'main', 'parse_args', 'run']

_LOGGER = logging.getLogger('uvis_geometry')

#: A function that processes one batch of labels, as :func:`process_day` does. It must
#: be defined at module level, so that worker processes can import it.
Worker = Callable[..., list[Result]]


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse the command line.

    Parameters:
        argv: The arguments, without the program name; None for ``sys.argv[1:]``.

    Returns:
        The parsed arguments.
    """

    parser = argparse.ArgumentParser(
        prog='uvis-geometry',
        description='Write the geometry FITS files of Cassini UVIS EUV and FUV '
                    'products.')
    parser.add_argument('src_root', metavar='SRC_ROOT',
                        help='directory or URL containing the COUVIS_nnnn volumes')
    parser.add_argument('out_root', metavar='OUT_ROOT', type=Path,
                        help='root of the output tree')
    parser.add_argument('--volumes', nargs='+', metavar='VOLUME',
                        help='volumes or ranges, e.g. COUVIS_0040 0041-0045 '
                             '(default: all)')
    parser.add_argument('--workers', type=_positive, default=1, metavar='N',
                        help='number of worker processes (default: 1)')
    existing = parser.add_mutually_exclusive_group()
    existing.add_argument('--skip-existing', dest='overwrite', action='store_false',
                          help='leave existing files alone (the default)')
    existing.add_argument('--overwrite', dest='overwrite', action='store_true',
                          help='replace existing files')
    parser.set_defaults(overwrite=False)
    parser.add_argument('--dry-run', action='store_true',
                        help='list the labels and planned files; compute nothing')
    parser.add_argument('--limit', type=_positive, metavar='N',
                        help='process at most N labels')
    parser.add_argument('--manifest', type=Path, metavar='FILE',
                        help='CSV file to append one row per output to')
    parser.add_argument('--strict', action='store_true',
                        help='stop at the first failure, with its traceback')
    parser.add_argument('--log', type=Path, metavar='FILE',
                        help='also write the log, at DEBUG level, to this file')
    verbosity = parser.add_mutually_exclusive_group()
    verbosity.add_argument('-v', '--verbose', action='store_true',
                           help='log skipped files and tracebacks too')
    verbosity.add_argument('-q', '--quiet', action='store_true',
                           help='log only failures and the summary')
    parser.add_argument('--version', action='version',
                        version=f'%(prog)s {__version__}')
    return parser.parse_args(argv)


def _positive(text: str) -> int:
    """A positive integer, for argparse."""

    try:
        value = int(text)
    except ValueError:
        value = 0
    if value < 1:
        raise argparse.ArgumentTypeError(f'not a positive integer: {text!r}')
    return value


def day_batches(labels: Iterable[LabelFile]) -> Iterator[list[LabelFile]]:
    """Group labels, in walker order, into one batch per day directory.

    Parameters:
        labels: The labels, as :func:`~uvis_geometry.walker.find_labels` yields them.

    Yields:
        The labels of each day directory.
    """

    for (_, batch) in itertools.groupby(labels, key=lambda label: (label.volume,
                                                                   label.day)):
        yield list(batch)


class Manifest:
    """A CSV file with one row per output, appended to as results arrive.

    The header row is written only when the file is new or empty, so a resumed run
    adds to the same manifest. Each row is flushed at once, so the manifest of an
    interrupted run is complete up to the interruption.
    """

    def __init__(self, path: Path) -> None:
        """Open the manifest.

        Parameters:
            path: The CSV file; its directory is created if needed.
        """

        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        self._file: TextIO = path.open('a', newline='', encoding='utf-8')
        self._writer = csv.DictWriter(self._file, fieldnames=MANIFEST_FIELDS)
        if new:
            self._writer.writeheader()

    def write(self, result: Result) -> None:
        """Append one result."""

        self._writer.writerow(result.manifest_row())
        self._file.flush()

    def close(self) -> None:
        """Close the file."""

        self._file.close()


def run(batches: Iterable[list[LabelFile]], out_root: Path, *, workers: int = 1,
        overwrite: bool = False, dry_run: bool = False, strict: bool = False,
        on_result: Callable[[Result], None] | None = None,
        worker: Worker = process_day) -> collections.Counter[Status]:
    """Process batches of labels, in this process or in a pool of worker processes.

    Parameters:
        batches: The batches of labels, as :func:`day_batches` yields them.
        out_root: The root of the output tree.
        workers: The number of worker processes; with 1, or for a dry run, everything
            runs in this process.
        overwrite: True to replace existing files.
        dry_run: True to compute nothing.
        strict: True to stop at the first failure by raising it.
        on_result: A function called with each result, in this process, as it arrives.
        worker: The function that processes one batch; :func:`process_day` except in
            tests.

    Returns:
        The number of results with each status.
    """

    counts: collections.Counter[Status] = collections.Counter()
    options = {'overwrite': overwrite, 'dry_run': dry_run, 'strict': strict}

    def report(results: list[Result]) -> None:
        for result in results:
            counts[result.status] += 1
            if on_result is not None:
                on_result(result)

    if workers == 1 or dry_run:
        for batch in batches:
            report(worker(batch, out_root, **options))
        return counts

    # Keep a few batches queued per worker, rather than submitting them all, so that
    # work starts before a slow walk over a URL has finished.
    context = multiprocessing.get_context('spawn')
    executor = ProcessPoolExecutor(max_workers=workers, mp_context=context)
    pending: set[Future[list[Result]]] = set()
    try:
        for batch in batches:
            pending.add(executor.submit(worker, batch, out_root, **options))
            while len(pending) >= 2 * workers:
                (done, pending) = wait(pending, return_when=FIRST_COMPLETED)
                for future in done:
                    report(future.result())
        while pending:
            (done, pending) = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                report(future.result())
    finally:
        executor.shutdown(cancel_futures=True)
    return counts


def _configure_logging(args: argparse.Namespace) -> list[logging.Handler]:
    """Log to stderr at the level the options choose, and to the log file if given.

    Returns:
        The handlers added, to be removed and closed when the run ends.
    """

    level = (logging.DEBUG if args.verbose else
             logging.WARNING if args.quiet else logging.INFO)
    console = logging.StreamHandler()
    console.setLevel(level)
    console.setFormatter(logging.Formatter('%(message)s'))
    handlers: list[logging.Handler] = [console]
    if args.log is not None:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        logfile = logging.FileHandler(args.log, encoding='utf-8')
        logfile.setLevel(logging.DEBUG)
        logfile.setFormatter(logging.Formatter('%(asctime)s %(levelname)s %(message)s'))
        handlers.append(logfile)
    for handler in handlers:
        _LOGGER.addHandler(handler)
    _LOGGER.setLevel(logging.DEBUG)
    _LOGGER.propagate = False
    return handlers


def _log_result(result: Result) -> None:
    """Log one result at a level that depends on its status."""

    name = f'{result.volume}/DATA/{result.day}/{result.product_id}{result.window}'
    if result.status is Status.WRITTEN:
        rings = 'rings' if result.rings else 'no rings'
        _LOGGER.info('written %s: NZ %d, NT %d, NYG %d, %s; %s; %.1f s', name,
                     result.nz, result.nt, result.nyg, result.bodies, rings,
                     result.elapsed)
    elif result.status is Status.ERROR:
        _LOGGER.warning('failed %s: %s', name, result.reason)
        _LOGGER.debug('%s', result.details.rstrip())
    elif result.status is Status.SKIPPED:
        _LOGGER.debug('skipped %s: %s', name, result.reason)
    elif result.status is Status.NOT_QUBE:
        _LOGGER.info('not a QUBE %s: %s', name, result.reason)
    else:
        _LOGGER.info('planned %s -> %s', name, result.path)


def main(argv: Sequence[str] | None = None, *, worker: Worker = process_day) -> int:
    """Run the ``uvis-geometry`` command.

    Parameters:
        argv: The arguments, without the program name; None for ``sys.argv[1:]``.
        worker: As for :func:`run`.

    Returns:
        The exit status: 0 if nothing failed, 1 if a product failed, and 2 if the
        volumes or the source tree are invalid.
    """

    args = parse_args(argv)
    handlers = _configure_logging(args)
    try:
        return _main(args, worker)
    finally:
        for handler in handlers:
            _LOGGER.removeHandler(handler)
            handler.close()


def _main(args: argparse.Namespace, worker: Worker) -> int:
    """The body of :func:`main`, once logging is configured."""

    try:
        volumes = parse_volumes(args.volumes) if args.volumes else None
        labels: Iterable[LabelFile] = find_labels(args.src_root, volumes)
        if args.limit is not None:
            labels = itertools.islice(labels, args.limit)
        manifest = Manifest(args.manifest) if args.manifest is not None else None

        def on_result(result: Result) -> None:
            _log_result(result)
            if manifest is not None:
                manifest.write(result)

        try:
            counts = run(day_batches(labels), args.out_root, workers=args.workers,
                         overwrite=args.overwrite, dry_run=args.dry_run,
                         strict=args.strict, on_result=on_result, worker=worker)
        finally:
            if manifest is not None:
                manifest.close()
    except WalkerError as error:
        _LOGGER.error('%s', error)
        return 2

    summary = ', '.join(f'{counts[status]} {status}' for status in Status
                        if counts[status])
    _LOGGER.warning('done: %s', summary or 'no labels found')
    return 1 if counts[Status.ERROR] else 0
