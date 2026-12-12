##########################################################################################
# tests/test_bodies.py
##########################################################################################

from typing import Any

import numpy as np
import oops
import pytest

import tests.toy_system as toy
from uvis_geometry import bodies
from uvis_geometry.bodies import (
    BodyTrack,
    Tracker,
    candidate_names,
    select_bodies,
    track_body,
)
from uvis_geometry.sampling import Sampling


@pytest.mark.usefixtures('toy')
@pytest.mark.parametrize(('target', 'always'), [
    ('SATURN', ['SATURN']),
    ('saturn', ['SATURN']),
    ('BIGMOON', ['SATURN', 'BIGMOON']),
    (None, ['SATURN']),
    ('SKY', ['SATURN']),
    ('SATURN_RING_PLANE', ['SATURN']),
    ('SUN', ['SATURN']),
])
def test_candidate_names(target: str | None, always: list[str]) -> None:
    (got_always, moons) = candidate_names(target)
    assert got_always == always
    assert moons == [m for m in ('BIGMOON', 'FARMOON', 'MOONLET') if m not in always]


@pytest.mark.usefixtures('toy')
def test_candidate_names_of_another_planet() -> None:
    sun = oops.Body.lookup('SUN')
    path = oops.path.LinearPath(oops.Vector3((7.e8, 0., 0.)), toy.T0, 'SSB')
    jupiter = oops.Body('JUPITER', path, 'J2000', sun)
    jupiter.add_keywords(['PLANET'])
    io = oops.Body('IO', path, 'J2000', jupiter)
    io.add_keywords(['SATELLITE'])
    assert candidate_names('JUPITER') == (['SATURN', 'JUPITER'],
                                          ['BIGMOON', 'FARMOON', 'MOONLET', 'IO'])
    assert candidate_names('IO') == (['SATURN', 'IO'],
                                     ['BIGMOON', 'FARMOON', 'MOONLET'])


@pytest.mark.usefixtures('toy')
def test_tracks() -> None:
    product = toy.toy_product(0.)
    sampling = Sampling.for_observation(product.obs)
    tracker = Tracker(sampling)

    saturn = tracker.track('SATURN')
    assert saturn.ra.shape == saturn.u.shape == (3, 4)
    assert np.degrees(saturn.ra) == pytest.approx(90.)
    assert np.degrees(saturn.dec) == pytest.approx(0., abs=1.e-9)
    assert saturn.distance == pytest.approx(toy.DISTANCE)
    assert saturn.u == pytest.approx(0.5)
    assert saturn.v == pytest.approx(32.)
    assert (saturn.radius, saturn.equatorial_radius) == (60268., 60268.)
    assert saturn.diameter_pixels(sampling) == pytest.approx(60.268)
    (ru, rv) = saturn.radius_uv(sampling)
    assert ru == pytest.approx(15.067)
    assert rv == pytest.approx(30.134)

    # FARMOON is 68 degrees from the boresight but still ahead of the FOV plane.
    far = track_body('FARMOON', sampling)
    assert np.all(np.isfinite(far.u))
    assert far.v == pytest.approx(32. + 2.5 / toy.SLIT[1], rel=1.e-6)


@pytest.mark.usefixtures('toy')
def test_track_behind_the_instrument() -> None:
    # Looking away from Saturn: its direction is more than 90 degrees from the boresight.
    cmatrix = -toy.instrument_cmatrix(0.)
    cmatrix[0] *= -1.                       # keep the matrix a rotation
    frame = oops.frame.Cmatrix(cmatrix, 'J2000')
    product = toy.toy_product(0., frame=frame)
    sampling = Sampling.for_observation(product.obs)
    track = Tracker(sampling).track('SATURN')
    assert np.all(np.isnan(track.u))
    assert np.all(np.isnan(track.v))
    assert not track.in_view(sampling)


def _track(u: Any, v: Any, distance: float = 1.e6, radius: float = 100.) -> BodyTrack:
    u = np.asarray(u, dtype=float)
    v = np.broadcast_to(np.asarray(v, dtype=float), u.shape)
    return BodyTrack('X', None, np.zeros(u.shape), np.zeros(u.shape),
                     np.full(u.shape, distance), u, np.array(v), radius, radius)


@pytest.mark.usefixtures('toy')
@pytest.mark.parametrize(('u', 'v', 'expected'), [
    ([[0.5]] * 3, 10., True),                       # in the slit
    ([[-3.], [-2.], [-1.]], 10., False),            # beside the slit
    ([[-3.], [-2.], [-0.04]], 10., True),           # its edge reaches the slit
    ([[-30.], [0.5], [30.]], 10., True),            # in the slit at the middle sample
    ([[-30.], [-20.], [30.]], 10., True),           # crosses between samples
    ([[-30.], [-20.], [30.]], 70., False),          # crosses, but beyond the window
    ([[-30.], [-20.], [30.]], 64.04, True),         # crosses, and its edge is in it
    ([[-30., 3.], [-20., 30.]], 10., False),        # crosses only between readouts
])
def test_in_view(u: Any, v: float, expected: bool) -> None:
    sampling = Sampling.for_observation(toy.toy_product(0., nz=len(u[0])).obs)
    # radius 100 km at 1e6 km: 0.05 slit widths and 0.1 rows
    assert _track(u, v).in_view(sampling) is expected


@pytest.mark.usefixtures('toy')
def test_in_view_of_some_readouts() -> None:
    sampling = Sampling.for_observation(toy.toy_product(0., nz=2).obs)
    track = _track([[0.5, 9.], [0.5, 9.], [0.5, 9.]], 10.)
    assert track.in_view(sampling, slice(0, 1))
    assert not track.in_view(sampling, slice(1, 2))


@pytest.mark.usefixtures('toy')
def test_select_bodies() -> None:
    sampling = Sampling.for_observation(toy.toy_product(0.).obs)
    selection = select_bodies(sampling, 'SATURN')
    assert selection.names == ('SATURN', 'BIGMOON')
    assert selection.excluded['FARMOON'] == 'not in the field of view'
    assert selection.excluded['MOONLET'].startswith('largest projected diameter 0.0004')

    # From 30 degrees above the ring plane, BIGMOON is far out of view, but the target
    # is always included.
    sampling = Sampling.for_observation(toy.toy_product(30.).obs)
    assert select_bodies(sampling, 'SATURN').names == ('SATURN',)
    assert select_bodies(sampling, 'FARMOON').names == ('SATURN', 'FARMOON')


@pytest.mark.usefixtures('toy')
def test_select_bodies_skips_a_moon_without_geometry(monkeypatch: pytest.MonkeyPatch,
                                                     ) -> None:
    original = Tracker.track

    def track(self: Tracker, name: str) -> BodyTrack:
        if name == 'FARMOON':
            raise LookupError('no ephemeris')
        return original(self, name)

    monkeypatch.setattr(Tracker, 'track', track)
    sampling = Sampling.for_observation(toy.toy_product(0.).obs)
    selection = select_bodies(sampling, 'SATURN')
    assert selection.excluded['FARMOON'] == 'no geometry: no ephemeris'


@pytest.mark.usefixtures('toy')
def test_select_bodies_rejects_a_long_name(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bodies, 'NAME_WIDTH', 6)
    sampling = Sampling.for_observation(toy.toy_product(0.).obs)
    with pytest.raises(ValueError, match="'BIGMOON' is longer than 6"):
        select_bodies(sampling, 'SATURN')
