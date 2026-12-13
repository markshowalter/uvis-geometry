##########################################################################################
# uvis_geometry/products.py
##########################################################################################
"""Turn a UVIS EUV or FUV label into the observations that the geometry is computed on.

:func:`load_product` reads a label through the Cassini UVIS host of OOPS
(:class:`host_cassini.oops.CassiniUVIS`), which returns one observation per window of the
QUBE. Those observations follow the stored data: their field of view is binned by
LINE_BIN, and a cube that was binned to one line on board is a single
:class:`~oops.observation.Pixel` covering the whole slit.

The backplanes instead sample every unbinned detector row of the window, so for each
window this module builds a second, **geometry observation**: a
:class:`~oops.observation.TimedImage` with the host observation's cadence, path, frame
and subfields, but with an unbinned field of view of NYG = IMG_YMAX - IMG_YMIN + 1 rows.
Its shape is ``(NYG, NZ)``, with axes ``('v', 'ut')``.
"""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import oops
from filecache import FCPath

from .pointing import MAX_BRIDGED_GAP, bridged_frame

__all__ = [
    'DETECTOR_LINES',
    'KERNEL_OPTIONS',
    'QUICK_SETTINGS',
    'NotAQubeError',
    'ProductError',
    'Window',
    'WindowObservation',
    'full_slit_fov',
    'geometry_observation',
    'load_product',
    'windows_from_label',
]

#: The number of rows (lines) along the slit of the EUV and FUV detectors.
DETECTOR_LINES = 64

# oops's type stubs don't declare the attributes that every Observation and FOV has
# (fov, cadence, path, frame, subfields, uv_shape, uv_scale, ...), so they are typed as
# Any here.
_Observation = Any
_FOV = Any

#: The keyword arguments of :meth:`CassiniUVIS.initialize`: reconstructed C and SP
#: kernels as they existed on 2026-12-12, so that every run uses the same kernels. The
#: other options keep their defaults.
KERNEL_OPTIONS: Mapping[str, Any] = {
    'ck'  : 'reconstructed',
    'spk' : 'reconstructed',
    'asof': '2026-12-12',
}

#: Overrides of OOPS's "quick" settings (``oops.config.QUICK.dictionary``), applied by
#: :func:`load_product`. When OOPS evaluates a frame or path at many times, as it does
#: for every pixel of a backplane, it interpolates between samples of it. The default
#: sample spacing, 0.05 s, makes the interpolation table for a long product cost more
#: than evaluating SPICE directly; 1 s gives the same float32 results on the test
#: products, many times faster. (10 s does not: Saturn's ring radii moved by 60 km.)
QUICK_SETTINGS: Mapping[str, float] = {
    'frame_time_step': 1.,
    'path_time_step': 1.,
}


class ProductError(ValueError):
    """A label describes a product that this package cannot process."""


class NotAQubeError(ProductError):
    """The label is not of an EUV or FUV QUBE, so it has no geometry file."""


@dataclass(frozen=True)
class Window:
    """One window of a UVIS QUBE, with the keywords of the FITS primary header.

    All indices are zero-based and inclusive, as in the PDS3 label.

    Attributes:
        index: The zero-based index of this window in the label.
        count: The number of windows in the label.
        img_xmin: The first band (UL_CORNER_BAND).
        img_xmax: The last band (LR_CORNER_BAND).
        img_ymin: The first detector row (UL_CORNER_LINE).
        img_ymax: The last detector row (LR_CORNER_LINE).
        img_xbin: The binning factor along the spectral axis (BAND_BIN).
        img_ybin: The binning factor along the slit (LINE_BIN).
    """

    index: int
    count: int
    img_xmin: int
    img_xmax: int
    img_ymin: int
    img_ymax: int
    img_xbin: int
    img_ybin: int

    @property
    def suffix(self) -> str:
        """The window letter of the output file name.

        ``'A'``, ``'B'``, ... for a product with more than one window; an empty string
        for a product with one window.
        """

        return chr(ord('A') + self.index) if self.count > 1 else ''

    @property
    def nyg(self) -> int:
        """The number of unbinned detector rows in the window (NYG)."""

        return self.img_ymax - self.img_ymin + 1

    @property
    def line_window(self) -> tuple[int, int]:
        """The rows as ``(first, one past the last)``, as the host's ``line_window``."""

        return (self.img_ymin, self.img_ymax + 1)


@dataclass(frozen=True)
class WindowObservation:
    """The observations of one window of a product.

    Attributes:
        window: The window.
        host_obs: The observation returned by the Cassini UVIS host, which follows the
            stored (binned) data.
        obs: The geometry observation, which samples every unbinned row of the window.
    """

    window: Window
    host_obs: _Observation
    obs: _Observation

    @property
    def nz(self) -> int:
        """The number of readouts (NZ)."""

        return int(self.obs.cadence.shape[0])


def windows_from_label(label: Mapping[str, Any]) -> tuple[Window, ...]:
    """The windows of a QUBE, as its PDS3 label defines them.

    Parameters:
        label: The label as a dictionary, as :mod:`pdsparser` returns it. The QUBE
            object's corner and binning keywords are each an integer, for one window,
            or a list with one integer per window.

    Returns:
        One :class:`Window` per window, in label order.

    Raises:
        NotAQubeError: If the label has no QUBE object.
        ProductError: If the window keywords are missing, inconsistent or out of range.
    """

    qube = label.get('QUBE')
    if qube is None:
        raise NotAQubeError(f'{label.get("PRODUCT_ID", "label")} has no QUBE object')

    keys = ('UL_CORNER_BAND', 'LR_CORNER_BAND', 'UL_CORNER_LINE', 'LR_CORNER_LINE',
            'BAND_BIN', 'LINE_BIN')
    try:
        values = [_as_list(qube[key]) for key in keys]
    except KeyError as e:
        raise ProductError(f'QUBE keyword {e.args[0]} is missing') from None

    count = len(values[0])
    if count == 0 or any(len(v) != count for v in values):
        raise ProductError('QUBE window keywords have inconsistent lengths')

    windows = []
    for index in range(count):
        (x0, x1, y0, y1, xbin, ybin) = (v[index] for v in values)
        if not 0 <= y0 <= y1 < DETECTOR_LINES:
            raise ProductError(f'invalid line window {y0}-{y1}')
        if not 0 <= x0 <= x1:
            raise ProductError(f'invalid band window {x0}-{x1}')
        if xbin < 1 or ybin < 1:
            raise ProductError(f'invalid binning {xbin}x{ybin}')
        windows.append(Window(index, count, x0, x1, y0, y1, xbin, ybin))
    return tuple(windows)


def _as_list(value: Any) -> list[int]:
    """A label value that is an integer or a list of integers, as a list."""

    items = value if isinstance(value, (list, tuple)) else [value]
    for item in items:
        if isinstance(item, bool) or not isinstance(item, numbers.Integral):
            raise ProductError(f'QUBE window value {item!r} is not an integer')
    return [int(item) for item in items]


def full_slit_fov(fov: _FOV) -> _FOV:
    """The unbinned FOV of the whole slit, one pixel per detector row.

    The host's FOV is a :class:`~oops.fov.FlatFOV` of the whole detector, possibly
    wrapped in a :class:`~oops.fov.SliceFOV` for the line window and a
    :class:`~oops.fov.SubsampledFOV` for LINE_BIN. The detector FOV has either one pixel
    per row (64 rows) or, for a cube binned to one line on board, one pixel for the
    whole slit; the latter is split into 64 rows here.

    Parameters:
        fov: The FOV of a host observation.

    Returns:
        A FlatFOV with ``uv_shape`` (1, 64).

    Raises:
        ProductError: If the FOV is not of the expected form.
    """

    while isinstance(fov, (oops.fov.SliceFOV, oops.fov.SubsampledFOV)):
        fov = fov.fov
    if not isinstance(fov, oops.fov.FlatFOV):
        raise ProductError(f'unexpected detector FOV {type(fov).__name__}')

    (nu, nv) = (int(n) for n in np.ravel(fov.uv_shape.vals))
    (su, sv) = (float(s) for s in np.ravel(fov.uv_scale.vals))
    if (nu, nv) == (1, DETECTOR_LINES):
        return fov
    if (nu, nv) == (1, 1):
        return oops.fov.FlatFOV((su, sv / DETECTOR_LINES), (1, DETECTOR_LINES))
    raise ProductError(f'unexpected detector FOV shape {(nu, nv)}')


def geometry_observation(host_obs: _Observation, window: Window, *,
                         frame: Any = None) -> _Observation:
    """The observation that samples every unbinned detector row of one window.

    Parameters:
        host_obs: The host's observation of this window.
        window: The window.
        frame: The instrument frame; None for the host observation's frame.

    Returns:
        A TimedImage with axes ``('v', 'ut')`` and shape ``(NYG, NZ)``, with the host
        observation's cadence, path, frame (unless `frame` is given) and subfields
        (except ``data``). It also has the subfield ``window``.

    Raises:
        ProductError: If the host observation's FOV is not of the expected form.
    """

    fov = full_slit_fov(host_obs.fov)
    if window.line_window != (0, DETECTOR_LINES):
        fov = oops.fov.SliceFOV(fov, (0, window.img_ymin), (1, window.nyg))

    subfields = {key: value for (key, value) in host_obs.subfields.items()
                 if key != 'data'}
    subfields['window'] = window
    return oops.observation.TimedImage(('v', 'ut'), cadence=host_obs.cadence, fov=fov,
                                       path=host_obs.path,
                                       frame=host_obs.frame if frame is None else frame,
                                       **subfields)


def load_product(label_path: str | Path | FCPath, *,
                 max_gap: float = MAX_BRIDGED_GAP) -> tuple[WindowObservation, ...]:
    """The observations of every window of one UVIS EUV or FUV product.

    The Cassini UVIS host is initialized with :data:`KERNEL_OPTIONS` the first time this
    is called, and OOPS's quick settings are updated with :data:`QUICK_SETTINGS`; it
    loads whatever SPICE kernels the product needs. Only the label is read, never the
    data file.

    If the C kernels leave a gap near the product's time span, the geometry
    observations use a :class:`~uvis_geometry.pointing.BridgedFrame`, which interpolates
    the pointing across gaps of up to `max_gap` seconds and masks it in longer ones.

    Parameters:
        label_path: The path or URL of the PDS3 label.
        max_gap: The longest gap in the C-kernel coverage, in seconds, to bridge.

    Returns:
        One :class:`WindowObservation` per window, in label order.

    Raises:
        NotAQubeError: If the product is not an EUV or FUV QUBE.
        ProductError: If the label or the host's observations are not as expected.
        oops.host.HostError: If the host cannot read the label.
    """

    from host_cassini.oops import CassiniUVIS

    CassiniUVIS.initialize(**KERNEL_OPTIONS)
    oops.config.QUICK.dictionary.update(QUICK_SETTINGS)
    result = CassiniUVIS.from_file(FCPath(label_path), astrometry=True, enclose=False)
    host_observations: Sequence[_Observation] = (
        result if isinstance(result, tuple) else (result,))

    first = host_observations[0].subfields
    name = first.get('basename', str(label_path))
    if first.get('product_type') != 'QUBE':
        raise NotAQubeError(f'{name} is a {first.get("product_type")}, not a QUBE')
    if first.get('detector') not in ('EUV', 'FUV'):
        raise NotAQubeError(f'{name} is from the {first.get("detector")} detector')

    windows = windows_from_label(first['label_dict'])
    if len(windows) != len(host_observations):
        raise ProductError(f'{name}: the label defines {len(windows)} windows but the '
                           f'host returned {len(host_observations)}')

    # Every window has the same cadence and frame, so one frame serves them all.
    frame = bridged_frame(host_observations[0], max_gap=max_gap)
    products = []
    for (window, host_obs) in zip(windows, host_observations, strict=True):
        line_window = tuple(host_obs.subfields['line_window'])
        if line_window != window.line_window:
            raise ProductError(f'{name}: host line window {line_window} does not '
                               f'match the label {window.line_window}')
        products.append(WindowObservation(
            window, host_obs, geometry_observation(host_obs, window, frame=frame)))
    return tuple(products)
