##########################################################################################
# uvis_geometry/__init__.py
##########################################################################################
"""Geometry tools for Cassini UVIS observations."""

try:
    from ._version import __version__
except ImportError:  # pragma: no cover
    __version__ = 'Version unspecified'

__all__ = ['__version__']
