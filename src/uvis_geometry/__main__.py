##########################################################################################
# uvis_geometry/__main__.py
##########################################################################################
"""``python -m uvis_geometry``: the same as the ``uvis-geometry`` command."""

import sys

from .cli import main

if __name__ == '__main__':      # pragma: no branch
    sys.exit(main())
