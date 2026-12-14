# uvis-geometry

<!-- pyml disable MD025 -->
[![GitHub release; latest by date](https://img.shields.io/github/v/release/markshowalter/uvis-geometry)](https://github.com/markshowalter/uvis-geometry/releases)
[![GitHub Release Date](https://img.shields.io/github/release-date/markshowalter/uvis-geometry)](https://github.com/markshowalter/uvis-geometry/releases)
[![Test Status](https://img.shields.io/github/actions/workflow/status/markshowalter/uvis-geometry/run-tests.yml?branch=main)](https://github.com/markshowalter/uvis-geometry/actions)
[![Documentation Status](https://readthedocs.org/projects/uvis-geometry/badge/?version=latest)](https://uvis-geometry.readthedocs.io/en/latest/?badge=latest)
[![Code coverage](https://img.shields.io/codecov/c/github/markshowalter/uvis-geometry/main?logo=codecov)](https://codecov.io/gh/markshowalter/uvis-geometry)
<br />
[![PyPI - Version](https://img.shields.io/pypi/v/uvis-geometry)](https://pypi.org/project/uvis-geometry)
[![PyPI - Format](https://img.shields.io/pypi/format/uvis-geometry)](https://pypi.org/project/uvis-geometry)
[![PyPI - Downloads](https://img.shields.io/pypi/dm/uvis-geometry)](https://pypi.org/project/uvis-geometry)
[![PyPI - Python Version](https://img.shields.io/pypi/pyversions/uvis-geometry)](https://pypi.org/project/uvis-geometry)
<br />
[![GitHub commits since latest release](https://img.shields.io/github/commits-since/markshowalter/uvis-geometry/latest)](https://github.com/markshowalter/uvis-geometry/commits/main/)
[![GitHub commit activity](https://img.shields.io/github/commit-activity/m/markshowalter/uvis-geometry)](https://github.com/markshowalter/uvis-geometry/commits/main/)
[![GitHub last commit](https://img.shields.io/github/last-commit/markshowalter/uvis-geometry)](https://github.com/markshowalter/uvis-geometry/commits/main/)
<br />
[![Number of GitHub open issues](https://img.shields.io/github/issues-raw/markshowalter/uvis-geometry)](https://github.com/markshowalter/uvis-geometry/issues)
[![Number of GitHub closed issues](https://img.shields.io/github/issues-closed-raw/markshowalter/uvis-geometry)](https://github.com/markshowalter/uvis-geometry/issues)
[![Number of GitHub open pull requests](https://img.shields.io/github/issues-pr-raw/markshowalter/uvis-geometry)](https://github.com/markshowalter/uvis-geometry/pulls)
[![Number of GitHub closed pull requests](https://img.shields.io/github/issues-pr-closed-raw/markshowalter/uvis-geometry)](https://github.com/markshowalter/uvis-geometry/pulls)
<br />
![GitHub License](https://img.shields.io/github/license/markshowalter/uvis-geometry)
[![Number of GitHub stars](https://img.shields.io/github/stars/markshowalter/uvis-geometry)](https://github.com/markshowalter/uvis-geometry/stargazers)
![GitHub forks](https://img.shields.io/github/forks/markshowalter/uvis-geometry)
[![DOI](https://zenodo.org/badge/uvis-geometry.svg)](https://zenodo.org/badge/latestdoi/uvis-geometry)
<!-- start-after-point -->

# Cassini UVIS Geometry (uvis-geometry)

## Overview

`uvis-geometry` is a Python library of geometry tools for observations made by the
Ultraviolet Imaging Spectrograph (UVIS) on the Cassini spacecraft.

This project is in early development.

## Installation

```bash
pip install uvis-geometry
```

## Usage

The `uvis-geometry` command writes a geometry FITS file for every EUV and FUV product
under a tree of COUVIS volumes, which can be a local directory or a URL:

```bash
uvis-geometry https://pds-rings.seti.org/holdings/volumes/COUVIS_0xxx out \
    --volumes COUVIS_0040 --workers 4 --manifest out/run.csv --log out/run.log
```

Each file has all ten HDUs of the UVIS FITS layout. The geometry tables (SC_GEOM,
BODY_GEOM, GENERAL_GEOM, RING_GEOM and KERNELS) are filled. The science HDUs (the
primary array, RAW_COUNTS, CAL_FACTOR, BACKGROUND and WAVELENGTH) are written without
data, to be filled from the counts later; the primary header says so with
`PIPESTAT = 'GEOMETRY_ONLY'`.

Existing files are skipped unless `--overwrite` is given, so an interrupted run resumes
where it stopped. `--dry-run` lists the planned files; `uvis-geometry --help` lists
every option. The SPICE kernels come from the database that `rms-host-cassini` uses,
named by the `SPICE_SQLITE_DB_NAME` environment variable.

## Documentation

Full documentation is published at
[uvis-geometry.readthedocs.io](https://uvis-geometry.readthedocs.io). The
[User's Guide](https://uvis-geometry.readthedocs.io/en/latest/userguide.html)
introduces the core concepts; the
[API reference](https://uvis-geometry.readthedocs.io/en/latest/module.html)
documents every public function.

To build the documentation locally, run `scripts/read-docs.sh`.

## Contributing

Information on contributing to this package can be found in the
[Contributing Guide](https://github.com/markshowalter/uvis-geometry/blob/main/CONTRIBUTING.md).

## Links

- [Documentation](https://uvis-geometry.readthedocs.io)
- [Repository](https://github.com/markshowalter/uvis-geometry)
- [Issue tracker](https://github.com/markshowalter/uvis-geometry/issues)
- [PyPI](https://pypi.org/project/uvis-geometry)

## Licensing

This code is licensed under the [Apache License v2.0](https://github.com/markshowalter/uvis-geometry/blob/main/LICENSE).
