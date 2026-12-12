##########################################################################################
# tests/test_version.py
##########################################################################################

import uvis_geometry


def test_version() -> None:
    assert isinstance(uvis_geometry.__version__, str)
    assert uvis_geometry.__version__
