##########################################################################################
# tests/conftest.py
##########################################################################################

import os
from pathlib import Path

import pytest


def _spice_available() -> bool:
    """True if the SPICE kernel database that rms-host-cassini needs is present."""
    db = os.environ.get('SPICE_SQLITE_DB_NAME', '')
    return bool(db) and Path(db).is_file()


def pytest_collection_modifyitems(config: pytest.Config,
                                  items: list[pytest.Item]) -> None:
    if _spice_available():
        return
    skip = pytest.mark.skip(reason='needs the SPICE kernel database '
                                   '(SPICE_SQLITE_DB_NAME)')
    for item in items:
        if 'spice' in item.keywords:
            item.add_marker(skip)
