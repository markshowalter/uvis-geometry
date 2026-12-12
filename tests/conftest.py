##########################################################################################
# tests/conftest.py
##########################################################################################

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.toy_system import toy_saturn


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


@pytest.fixture
def toy() -> Iterator[None]:
    """Swap OOPS's body registry for the toy Saturn system of toy_system.py."""

    with toy_saturn():
        yield
