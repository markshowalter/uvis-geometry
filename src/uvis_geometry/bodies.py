##########################################################################################
# uvis_geometry/bodies.py
##########################################################################################
"""Which bodies get a row in SC_GEOM and BODY_GEOM, and where their centers are.

The rules (PLAN.md, decision 7):

* **Saturn is always included,** and so is the observation's target, when it is a
  planet or a moon.
* **Every other moon** of Saturn, and of the target's planet if that isn't Saturn, is
  included only if it falls in the field of view swept by the slit during some
  integration **and** its largest projected diameter is at least half a pixel.

"Largest projected diameter" is the maximum over all the time samples of the body's
enclosing diameter divided by its distance, in units of the smaller angular dimension
of an unbinned pixel. "In the field of view" is decided from the apparent direction of
the body center and its enclosing angular radius: at some time sample its disk
overlaps the window, or between two time samples of one integration its center crosses
the slit while its disk overlaps the window rows.

Both tests use a :class:`BodyTrack`: the apparent direction and distance of the body
center at every time sample, which SC_GEOM needs too.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import oops

from .sampling import Sampling

__all__ = [
    'MIN_DIAMETER_PIXELS',
    'NAME_WIDTH',
    'QUICK',
    'BodyTrack',
    'Selection',
    'Tracker',
    'candidate_names',
    'center_backplane',
    'quick_options',
    'select_bodies',
    'track_body',
]

#: The smallest largest-projected-diameter, in pixels, of a moon that gets a row.
MIN_DIAMETER_PIXELS = 0.5

#: The width of the NAME column.
NAME_WIDTH = 12

_ALWAYS = 'SATURN'
_BODY_KEYWORDS = ('PLANET', 'SATELLITE')


def _lookup(name: str | None) -> Any:
    """The registered body with this name, or None if there is none."""

    if not name:
        return None
    try:
        return oops.Body.lookup(name.upper())
    except KeyError:
        return None


def _is_solid_body(body: Any) -> bool:
    """True for a planet or a moon, as opposed to a ring, a barycenter or the Sun."""

    return (body is not None
            and any(keyword in body.keywords for keyword in _BODY_KEYWORDS)
            and not body.is_ring)


def candidate_names(target: str | None) -> tuple[list[str], list[str]]:
    """The bodies that are always included and the moons that might be.

    Parameters:
        target: The observation's target name, as rms-host-cassini gives it; None or a
            name that is not a planet or a moon is ignored.

    Returns:
        A tuple (always, moons): the names that always get a row (Saturn, then the
        target if it is a different planet or moon), and the other moons to test, in
        registry order: the moons of Saturn, then those of the target's planet if that
        isn't Saturn.
    """

    always = [_ALWAYS]
    planets = [_ALWAYS]
    body = _lookup(target)
    if _is_solid_body(body):
        if body.name not in always:
            always.append(body.name)
        planet = body if 'PLANET' in body.keywords else body.parent
        if planet is not None and planet.name not in planets:
            planets.append(planet.name)

    moons = []
    for planet_name in planets:
        for child in oops.Body.lookup(planet_name).children:
            if ('SATELLITE' in child.keywords and not child.is_ring
                    and child.name not in always and child.name not in moons):
                moons.append(child.name)
    return (always, moons)


def center_backplane(sampling: Sampling) -> oops.Backplane:
    """A Backplane for the body-center quantities, with the shape ``(NT, NZ)``.

    The body-center (``center_*`` and ``sub_*``) backplanes depend only on time, so a
    single FOV point is enough.

    Parameters:
        sampling: The sampling of the window.

    Returns:
        The Backplane.
    """

    fov = sampling.obs.fov
    meshgrid = oops.Meshgrid(fov, (0.5, sampling.nyg / 2.))
    return oops.Backplane(sampling.obs, meshgrid, oops.Scalar(sampling.times))


@dataclass(frozen=True)
class BodyTrack:
    """The apparent position of one body center at every time sample.

    All arrays have the shape ``(NT, NZ)``.

    Attributes:
        name: The body name.
        body: The OOPS body.
        ra: Apparent right ascension of the center, J2000, radians.
        dec: Apparent declination of the center, J2000, radians.
        distance: Light-time distance from the spacecraft to the center, km.
        u: FOV coordinate of the center across the slit: 0 to 1 within the slit.
        v: FOV coordinate of the center along the slit: 0 to NYG within the window.
            Both u and v are NaN where the center is 90 degrees or more from the
            boresight.
        radius: The body's enclosing radius, km.
        equatorial_radius: The body's largest equatorial radius, km.
    """

    name: str
    body: Any = field(repr=False)
    ra: np.ndarray = field(repr=False)
    dec: np.ndarray = field(repr=False)
    distance: np.ndarray = field(repr=False)
    u: np.ndarray = field(repr=False)
    v: np.ndarray = field(repr=False)
    radius: float
    equatorial_radius: float

    def diameter_pixels(self, sampling: Sampling) -> np.ndarray:
        """The enclosing diameter in unbinned pixels at every time sample.

        Parameters:
            sampling: The sampling of the window.

        Returns:
            An array of shape ``(NT, NZ)``, in units of the smaller angular dimension
            of a pixel.
        """

        return 2. * self.radius / self.distance / _pixel_size(sampling)

    def radius_uv(self, sampling: Sampling) -> tuple[np.ndarray, np.ndarray]:
        """The enclosing angular radius in FOV units, across and along the slit.

        Parameters:
            sampling: The sampling of the window.

        Returns:
            Two arrays of shape ``(NT, NZ)``: the radius in slit widths and in rows.
        """

        (su, sv) = _pixel_scale(sampling)
        angle = self.radius / self.distance
        return (angle / su, angle / sv)

    def in_view(self, sampling: Sampling, zslice: slice = slice(None)) -> bool:
        """True if the body's disk falls in the FOV during some integration.

        Parameters:
            sampling: The sampling of the window.
            zslice: The readouts to consider; all of them by default.

        Returns:
            True if, at some time sample, the disk overlaps the window, or if, between
            two time samples of one integration, the center crosses the middle of the
            slit while the disk overlaps the window rows.
        """

        (ru, rv) = (r[:, zslice] for r in self.radius_uv(sampling))
        (u, v) = (self.u[:, zslice], self.v[:, zslice])
        rows = (v >= -rv) & (v <= sampling.nyg + rv)
        overlap = rows & (np.abs(u - 0.5) <= 0.5 + ru)
        if np.any(overlap):
            return True

        # A crossing between consecutive samples of the same integration (axis 0 is
        # the time within an integration).
        side = np.sign(u - 0.5)
        crossed = (side[:-1] * side[1:] <= 0.) & (rows[:-1] | rows[1:])
        return bool(np.any(crossed))


def _pixel_scale(sampling: Sampling) -> tuple[float, float]:
    """The angular size of a pixel across and along the slit, radians."""

    (su, sv) = np.ravel(sampling.obs.fov.uv_scale.vals)
    return (float(su), float(sv))


def _pixel_size(sampling: Sampling) -> float:
    """The smaller angular dimension of an unbinned pixel, radians."""

    return min(_pixel_scale(sampling))


#: OOPS "quick path" settings for the body-center tracks: paths are interpolated from
#: samples 10 s apart instead of the default 0.05 s, which makes a track of thousands of
#: time samples several times faster. Directions agree with the exact computation to
#: about 3e-8 rad; a pixel is 1e-3 rad or more.
QUICK = {'path_time_step': 10.}


def quick_options() -> dict[str, Any]:
    """The OOPS ``quick`` dictionary for body-center paths: the defaults plus QUICK."""

    return dict(oops.config.QUICK.dictionary, **QUICK)


class Tracker:
    """Computes body-center tracks for one window, sharing the work they have in common.

    Parameters:
        sampling: The sampling of the window.
    """

    def __init__(self, sampling: Sampling) -> None:
        self.sampling = sampling
        obs = sampling.obs
        self._time = oops.Scalar(sampling.times)
        self._event = oops.Event(self._time, oops.Vector3.ZERO, obs.path, 'J2000')
        self._xform = obs.frame.transform_at_time(self._time)
        self._quick = quick_options()

    def track(self, name: str) -> BodyTrack:
        """The track of one body center.

        Parameters:
            name: The registered body name.

        Returns:
            The track.
        """

        body = oops.Body.lookup(name)
        shape = self.sampling.times.shape
        (body_event, obs_event) = body.path.photon_to_event(self._event,
                                                            quick=self._quick)
        neg_arr_ap: Any = obs_event.neg_arr_ap
        los = neg_arr_ap.unit()                           # apparent direction, J2000
        (x, y, z) = np.moveaxis(np.broadcast_to(los.vals, shape + (3,)), -1, 0)
        ra = np.arctan2(y, x) % (2. * np.pi)
        dec = np.arcsin(np.clip(z, -1., 1.))
        light_time = np.asarray((obs_event.time - body_event.time).vals, dtype=float)
        distance = np.broadcast_to(light_time * oops.C, shape)

        # A direction 90 degrees or more from the boresight (+z) has no FOV position;
        # its tangent-plane projection would be huge or flip sign, so it is NaN.
        los_inst = self._xform.rotate(los)
        uv = self.sampling.obs.fov.uv_from_los(los_inst)
        uv_vals = np.array(np.broadcast_to(uv.vals, shape + (2,)))
        ahead = np.broadcast_to(np.asarray(los_inst.vals)[..., 2] > 0., shape)
        uv_vals[~ahead] = np.nan

        radii = getattr(body.surface, 'radii', None)
        equatorial = float(np.max(radii[:2])) if radii is not None else float(body.radius)
        return BodyTrack(name, body, ra, dec, np.array(distance),
                         np.array(uv_vals[..., 0]), np.array(uv_vals[..., 1]),
                         float(body.radius), equatorial)


def track_body(name: str, sampling: Sampling) -> BodyTrack:
    """The track of one body center; see :class:`Tracker` for many bodies.

    Parameters:
        name: The registered body name.
        sampling: The sampling of the window.

    Returns:
        The track.
    """

    return Tracker(sampling).track(name)


@dataclass(frozen=True)
class Selection:
    """The bodies chosen for one window.

    Attributes:
        tracks: The included bodies, in table-row order.
        excluded: For every candidate moon that was left out, the reason.
    """

    tracks: tuple[BodyTrack, ...]
    excluded: dict[str, str]

    @property
    def names(self) -> tuple[str, ...]:
        """The names of the included bodies, in table-row order."""

        return tuple(track.name for track in self.tracks)


def select_bodies(sampling: Sampling, target: str | None) -> Selection:
    """Choose the bodies that get a row in SC_GEOM and BODY_GEOM.

    Parameters:
        sampling: The sampling of the window.
        target: The observation's target name.

    Returns:
        The selection: Saturn first, then the target, then the moons that pass both
        tests, in registry order.

    Raises:
        ValueError: If a body name is longer than :data:`NAME_WIDTH` characters.
    """

    tracker = Tracker(sampling)
    (always, moons) = candidate_names(target)
    tracks = [tracker.track(name) for name in always]
    excluded = {}
    for name in moons:
        try:
            track = tracker.track(name)
        except (LookupError, RuntimeError, ValueError) as error:
            # A moon with no ephemeris for these times can't be in the file.
            excluded[name] = f'no geometry: {error}'
            continue
        diameter = float(np.nanmax(track.diameter_pixels(sampling)))
        if not track.in_view(sampling):
            excluded[name] = 'not in the field of view'
        elif diameter < MIN_DIAMETER_PIXELS:
            excluded[name] = f'largest projected diameter {diameter:.3g} pixel'
        else:
            tracks.append(track)

    for track in tracks:
        if len(track.name) > NAME_WIDTH:
            raise ValueError(f'body name {track.name!r} is longer than {NAME_WIDTH} '
                             'characters')
    return Selection(tuple(tracks), excluded)
