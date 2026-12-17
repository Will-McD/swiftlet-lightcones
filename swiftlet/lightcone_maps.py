#!/bin/env python
"""
This module is used to define write create maps from the output of SnapshotLightcones (all-sky and beams).

Two kinds of map: all-sky HEALPix maps of SnapshotAllSky lightcones (make_healpix_map, HealpixGeometry), and maps of
beams (SnapshotBeam, SnapshotSquareBeam) on a grid in the angles from the beam's axis (make_beam_map,
BeamGridGeometry). LightconeMap holds either, to add particles to over several calls and to write and read.

Two kinds of map: HEALPix maps of SnapshotAllSky lightcones (make_healpix_map, HealpixGeometry), and maps of beams
(SnapshotBeam, SnapshotSquareBeam) on a grid in the angles from the beam's axis (make_beam_map, BeamGridGeometry).
SnapshotLightconeMap holds both kinds of map and is used to manage adding particles to a map along with writing and
reading. A HEALPix map can also be made of a beam, with a MapCoverageWarning if it covers less than
MIN_HEALPIX_SKY_FRACTION_WARNING of the sky (45%): the rest of the map is empty but still held in memory.
A beam grid filled with particles has at most MAX_GRID_NPIX (16384) pixels along a side: larger of higher resolution
maps are made of several smaller ones.

HEALPix maps are made from the particles of a SnapshotAllSky lightcone (a LightconeOutput, as returned by
place_snapshot_particles_in_shell). Each particle adds a value to the map, given by a function of its properties,
e.g. its mass:

This module will contains methods to write all-sky HEALPix maps and projections of beams from:

*   LightconeOutput: pass the particle data from a lightcone to produce a map.
*   Write directly from the particles read from the simulations particle data, meaning the particles are not stored and
    returned as a LightconeOutput, instead they are directly added to a map. The methods should include an option to
    start from an empty map or from a filled map passed at the start.

The types of maps:

*   A HEALPix all sky map (as done for FLAMINGO on the fly maps), this option should only be possible for SnapshotAllSky
*   A projection of the beam (SnapshotBeam and SnapshotSquareBeam), using a fixed pixel size, set when starting the
    read and place step.

Smoothing and map updating is costly so it is enhanced with MPI and NUMBA where possible.

All map making methods for both types of maps (HEALPix, projection) require either the lightcone metadata or a
Simulation object to be able to determine the SPH kernel type used.

For the map making all methods, for all types requires that users to pass a particle value function, which computes the
values added to the map by each particle from the lightcones particles. The only input should be the particle data and
particle type, then it should output values as a unyt array.

e.g. for making a map of the gas particles masses

def particle_map_vals(particle_data, "PartType0"):
    return particle_data["Masses"]

Smoothing is done after this step and should only be carried out if smoothing=true


# for futute self:

Check if we can use swiftsimio visualisation.projection backends for efficient projection of beams, but will have to
handle comoving and physical cosmo arrays (as done in lightcone_projections) + think about how to manage particles with
different scale factors for physical properties.

"""

import sys
import os
import numpy as np
import h5py
import json
import healpy as hp
import unyt
import psutil
import warnings

try:
    from numba import njit, prange

    _HAVE_NUMBA = True
except ImportError:
    _HAVE_NUMBA = False

from .sph_kernels import ProjectedKernel, SPHKernel, get_kernel, kernel_of_simulation
from .simulation_suites import Simulation
from .snapshot_cosmology import SnapshotCosmology
from . import mpi_support
from . import snapshot_units as sw_units
from .snapshot_lightcone import SnapshotSquareBeam

__all__ = [
    "SnapshotLightconeMap",
    "HealpixGeometry",
    "BeamGridGeometry",
    "shifted_beam_vector",
    "make_healpix_map",
    "make_beam_map",
    "geometry_from_attributes",
    "list_maps",
    "get_angular_hsml",
    "deposit_healpix",
]


def report_rss(m):
    """Report the max RSS."""
    if psutil is not None:
        GB = 1024**3
        rss_gb = psutil.Process().memory_info().rss / GB
        print(f"RSS [{m}]: sum = {rss_gb:.2f} [GB]", flush=True)


# particles whose distance is more than this many smoothing lengths use the small angle approximation
# as given by LightconeIO smoothed_maps.py
SMALL_ANGLE_DISTANCE = 10.0

# number of particles whose pixels are found and weighted at once, to limit memory
DEPOSIT_CHUNK_SIZE = 100_000

# values are added to a map with a histogram of the whole map when there are at least this fraction of its number of
# pixels, otherwise only to the pixels touched
BINCOUNT_FRACTION = 0.25

# the smallest part of the sky a lightcone must cover to be mapped with HEALPix (a beam of radius 60 deg)
MIN_HEALPIX_SKY_FRACTION = 0.45


# warnings for creating an all-sky HEALPix map from a beam lightcone that doesn't cover a significant portion of the sky
class MapCoverageWarning(UserWarning):
    """
    Warning that creating a HEALPix all-sky map from a beam lightcone leaves a signigicant part of the sky empty and
    that the empty pixels are still held in memory when making the map.
    """


def _warn(m, category):
    """
    Warn, from the first caller outside SWIFTLET, so the warning points at the user's code (and is shown once there).

    :param  m:    the warning's message
    :type   m:    str
    :param  category:   the warning's class
    :type   category:   type
    """
    package = os.path.dirname(os.path.abspath(__file__)) + os.sep
    frame, level = sys._getframe(1), 2
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package):
        frame, level = frame.f_back, level + 1
    warnings.warn(m, category, stacklevel=level)


# the most pixels along each side of a beam map filled, larger maps will be made of several smaller ones
MAX_GRID_NPIX = 16384

# the preferred map units units, defaulted to when a maps units cannot written (e.g. SWIFT's snapshot units)
PREFERRED_UNITS = {
    unyt.dimensions.mass: "Msun",
    unyt.dimensions.length: "Mpc",
    unyt.dimensions.temperature: "K",
    unyt.dimensions.dimensionless: "dimensionless",
}


def _add_to_map(map_values, pixels, weights):
    """
    Add weights to the map at pixels (repeats allowed), without a temporary array the size of the map.

    With many weights for the map's size, a histogram of the whole map is added (np.bincount, fastest). If only a few
    weights only the pixels touched are sorted (using np.unique), so that a map with a large number of pixels doesn't
    need a temporary array of the same size (1.6 GB at nside 4096).
    """
    if len(pixels) == 0:
        return
    if BINCOUNT_FRACTION * len(map_values) <= len(pixels):
        map_values += np.bincount(pixels, weights=weights, minlength=len(map_values))
        return
    touched, where = np.unique(pixels, return_inverse=True)
    map_values[touched] += np.bincount(where.ravel(), weights=weights)


def lightcone_solid_angle(metadata):
    """
    Returns the solid angle [steradian] of a lightcone from its metadata, None if the metadata doesn't say.

    It is 4 pi for an all-sky lightcone, ``2 pi (1 - cos r)`` for a beam of radius r, and ``4 arcsin(sin^2(s / 2))``
    for a square beam of side s.

    :param  metadata:   the lightcone's metadata
    :type   metadata:   dict
    """
    lightcone_type = metadata.get("lightcone_type")
    if lightcone_type == "SnapshotAllSky":
        return 4.0 * np.pi
    if metadata.get("ang_side_length_deg") is not None:
        return float(4.0 * np.arcsin(np.sin(0.5 * np.deg2rad(float(metadata["ang_side_length_deg"]))) ** 2))
    if metadata.get("ang_radius_deg") is not None:
        return float(2.0 * np.pi * (1.0 - np.cos(np.deg2rad(float(metadata["ang_radius_deg"])))))
    return None


def shifted_beam_vector(input_beam_vector, dx_deg=0.0, dy_deg=0.0, input_square_rotation_deg=0.0):
    """
    Returns the beam_vector and square_rotation_deg for when the input beam of a beam map (SnapshotLightconeMap) made
    with input_beam_vector and input_square_rotation_deg is shifted by dx_deg and dy_deg.

    Note that the returned square_rotation_deg keeps the on-sky footprint of any SnapshotSquareBeam's made from the
    returned beam_vector aligned with a beam defined by the input_beam_vector and input_square_rotation_deg.

    :param  input_beam_vector:          direction vector of the line of sight as an array of 3 floats
    :type   input_beam_vector:          numpy.ndarray
    :param dx_deg:                      the shift in degrees on the beam map along the x-axis of the projection
    :type  dx_deg:                      float
    :param dy_deg:                      the shift in degrees on the beam map along the y-axis of the projection
    :type  dy_deg:                      float
    :param  input_square_rotation_deg:  angle [deg] to turn the square about its axis, from beam_transverse_e1
                                        towards beam_transverse_e2 (right-handed about the beam vector). 0 puts its
                                        sides along the transverse axes. Angles 90 apart give the same square, with
                                        its side_axes swapped.
    :type   input_square_rotation_deg:  float
    """
    b = np.asarray(input_beam_vector, float) / np.linalg.norm(input_beam_vector)
    u, v = SnapshotSquareBeam.side_axes_of(b, input_square_rotation_deg)

    # the direction at map angles (x, y) is (tan x, tan y, 1) in the frame (u, v, b)
    new = np.tan(np.deg2rad(dx_deg)) * u + np.tan(np.deg2rad(dy_deg)) * v + b
    new /= np.linalg.norm(new)

    # the new beam's side axes are slightly turned relative to the old ones: turn the square back
    u_new, v_new = SnapshotSquareBeam.side_axes_of(new, 0.0)
    u_old = u - (u @ new) * new  # old x axis, moved onto the new beam
    rotation = np.rad2deg(np.arctan2(u_old @ v_new, u_old @ u_new))
    return new, rotation


def get_angular_hsml(coords, hsml):
    """
    Return smoothing length [radians] using small angle approximation for consistency with SWIFT.

    :param coords:  the comoving coordinates [Mpc] of the particles in the lightcone frame
    :type  coords:  unyt.unyt_array
    :param hsml:    the comoving smoothing length of the particles [Mpc] read from the snapshots
    :type  hsml:    unyt.unyt_array
    """
    if hasattr(coords, "units"):
        coords = np.asarray(coords.to_value("Mpc"), dtype=float)
        hsml = np.asarray(hsml.to_value("Mpc"), dtype=float)

    dist_from_observer = np.sqrt(np.sum(coords**2, axis=1, dtype=float))
    use_small_angle = dist_from_observer > 10.0 * hsml
    r = hsml / dist_from_observer

    ang_hsml = unyt.unyt_array(np.zeros(coords.shape[0], dtype=float), units=unyt.radian)
    ang_hsml[use_small_angle] = r[use_small_angle]
    ang_hsml[~use_small_angle] = np.arctan(r[~use_small_angle])

    return ang_hsml


class HealpixGeometry:
    """Find pixels of an all-sky HEALPix map and their on-sky vectors."""

    def __init__(self, nside, nest=False):
        """
        :param  nside:  HEALPix resolution of the map
        :type   nside:  int
        :param  nest:   If True, the nested pixel ordering, otherwise ring
        :type   nest:   bool
        """
        import healpy as hp

        self._hp = hp
        self.nside = int(nside)
        if not hp.isnsideok(self.nside):
            raise ValueError(f"nside must be a power of 2, not {nside}")
        self.nest = bool(nest)
        self.npix = hp.nside2npix(self.nside)  # the number of pixels, as healpy names it
        self.nr_pixels = self.npix
        self.pixel_radius = hp.max_pixrad(self.nside)  # largest angle [radian] from a pixel's centre to its corners
        self.pixel_area = hp.nside2pixarea(self.nside)  # [steradian]
        self.shape = (self.npix,)

    def __repr__(self):  # noqa: D105
        return f"HEALPix nside {self.nside} ({'nest' if self.nest else 'ring'})"

    def __eq__(self, other):  # noqa: D105
        return isinstance(other, HealpixGeometry) and (other.nside, other.nest) == (self.nside, self.nest)

    __hash__ = None

    def attributes(self):
        """Returns the map's geometry as attributes to write with it, see geometry_from_attributes."""
        return {"geometry": "HEALPix", "nside": self.nside, "ordering": "NEST" if self.nest else "RING"}

    def check_fillable(self):
        """Do nothing: any HEALPix map can be filled with particles (MAX_GRID_NPIX is for beam grids)."""

    def check_lightcone(self, metadata, stacklevel=5):
        """
        Warn about lightcones covering less than MIN_HEALPIX_SKY_FRACTION of the sky (0.45 by default).

        Using a small fraction of the sky is inefficient as the empty pixels not covered by the lightcone are still held
        in memory and too small of a beam will not be visible in an all-sky map.

        :param  metadata:   the lightcone's metadata
        :type   metadata:   dict
        :param  stacklevel: stacklevel of the SnapshotGapWarning, to point at the user's call
        :type   stacklevel: int
        """
        lightcone_type = metadata.get("lightcone_type")
        if lightcone_type is None or lightcone_type == "SnapshotAllSky":
            return
        solid_angle = lightcone_solid_angle(metadata)
        if solid_angle is None or solid_angle < (1.0 - 1e-9) * MIN_HEALPIX_SKY_FRACTION * 4.0 * np.pi:
            covers = "" if solid_angle is None else f"covers {solid_angle / (4.0 * np.pi):.1%} of the sky,"
            warning_str = (
                f"HEALPix maps are all-sky and your lightcone covers only {solid_angle / (4.0 * np.pi):.2%} of the sky,"
                f" meaning a majority of the map will be empty pixels and the lightcones footprint might not be visible"
            )
            _warn(warning_str, MapCoverageWarning)

    def deposit(self, map_values, coordinates, values, angular_hsml=None, projected=None, chunk_size=None):
        """
        Add (in place) the values of particles to the map.

        :param  map_values:     the map, updated in place
        :type   map_values:     numpy.ndarray
        :param  coordinates:    positions of the particles relative to the observer, shape (N, 3)
        :type   coordinates:    unyt.unyt_array or numpy.ndarray
        :param  values:         value each particle adds to the map, shape (N,)
        :type   values:         numpy.ndarray
        :param  angular_hsml:   angular smoothing lengths [radian], shape (N,). If None, no smoothing
        :type   angular_hsml:   numpy.ndarray
        :param  projected:      the projected kernel, needed with angular_hsml
        :type   projected:      swiftlet.sph_kernels.ProjectedKernel
        :param  chunk_size:     number of smoothed particles weighted at once. If None, DEPOSIT_CHUNK_SIZE
        :type   chunk_size:     int
        """
        deposit_healpix(
            map_values, self, self.unit_vectors(coordinates), values, angular_hsml, projected, chunk_size=chunk_size
        )

    def unit_vectors(self, coords):
        """
        Returns the on-sky vectors for coordinates relative to the observer.

        :param  coords:    positions relative to the observer, shape (N, 3)
        :type   coords:    unyt.unyt_array or numpy.ndarray
        """
        if hasattr(coords, "units"):
            coords = np.asarray(coords.to_value("Mpc"), dtype=float)
        norm = np.sqrt(np.sum(coords**2, axis=1))[:, None]
        with np.errstate(invalid="ignore"):
            vectors = coords / norm
        return np.where(norm > 0, vectors, np.array([0.0, 0.0, 1.0]))  # a particle at the observer: any direction

    def pixel_of(self, vectors):
        """
        Returns the pixels indices pointed to by each on-sky vector.

        :param  vectors:    unit vectors, shape (N, 3)
        :type   vectors:    numpy.ndarray
        """
        return self._hp.vec2pix(self.nside, vectors[:, 0], vectors[:, 1], vectors[:, 2], nest=self.nest)

    def pixels_within(self, vector, radius):
        """
        Searches a radius around the point given by the on-sky vector.

        Returns the pixels within the radius and the angular offset [radian] of the pixel centres from the on-sky
        vector.

        The angles are found from the chords between the unit vectors, :math:`2 arcsin(|a - b| / 2)`, which keeps their
        precision at small angles, where arccos of the dot product loses it.

        :param  vector:     a unit vector, shape (3,)
        :type   vector:     numpy.ndarray
        :param  radius:     the angle [radian]
        :type   radius:     float
        """
        pixels = self._hp.query_disc(self.nside, vector, radius, nest=self.nest)
        centres = np.array(self._hp.pix2vec(self.nside, pixels, nest=self.nest)).T
        chord = np.sqrt(np.sum((centres - vector) ** 2, axis=1))
        return pixels, 2.0 * np.arcsin(np.minimum(0.5 * chord, 1.0))


class BeamGridGeometry:
    """
    Find the pixels of a map from a beam lightcone.

    These maps are a regular grid in the angles from the beam's axis along two transverse axes.

    A direction 'i' relative to the observer has the angles x = arctan(i.u / i.b) and y = arctan(i.v / i.b) [radian],
    with b the beam's axis and u, v the transverse axes (the side axes of a square beam).
    A square beam of side s is then exactly ``|x|, |y| <= s / 2``, and a circular beam of radius r lies
    within ``|x|, |y| <= r``.
    The grid is centred on the axis, with square pixels of pixel_size in x and y.

    The SPH kernel is evaluated at the true angle between each particle and pixel centre (no flat sky approximation),
    and the pixels' solid angles are exact (pixel_area), so the map is correct for beams of any size.
    """

    def __init__(
        self, beam_vector, half_width_deg, pixel_size_deg, side_axes=None, beam_radius_deg=None, beam_side_deg=None
    ):
        """
        :param  beam_vector:        the beam's axis, the direction of the line of sight
        :type   beam_vector:        array-like, shape (3,)
        :param  half_width_deg:     half the width [deg] of the map along u and v, one value for both or two
        :type   half_width_deg:     float or sequence of two floats
        :param  pixel_size_deg:     width [deg] of the pixels along u and v
        :type   pixel_size_deg:     float
        :param  side_axes:          the transverse axes (u, v) of the beam (i.e. perpendicular to the direction of the
                                    beam and to each other). If None, assume the same as used by SnapshotSquareBeam and
                                    SnapshotBeam for the beam (side_axes_of with no rotation).
        :type   side_axes:          tuple of two array-like
        :param  beam_radius_deg:    radius [deg] of a circular beam, for in_beam (not with beam_side_deg)
        :type   beam_radius_deg:    float
        :param  beam_side_deg:      side [deg] of a square beam along u and v, for in_beam (not with beam_radius_deg)
        :type   beam_side_deg:      float
        """
        from .snapshot_lightcone import SnapshotSquareBeam

        beam = np.asarray(beam_vector, dtype=float).reshape(3)

        if not np.linalg.norm(beam) > 0:
            raise ValueError(f"beam_vector must be a non-zero vector, not {beam_vector}")

        self.beam_vector = beam / np.linalg.norm(beam)

        # if no side axes give then assume the same axes as the beam lightcone
        if side_axes is None:
            side_axes = SnapshotSquareBeam.side_axes_of(self.beam_vector, 0.0)

        u, v = (np.asarray(axis, dtype=float).reshape(3) for axis in side_axes)
        u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
        # check transverse axes are actually perpendicular
        if max(abs(u @ self.beam_vector), abs(v @ self.beam_vector), abs(u @ v)) > 1e-6:
            raise ValueError("side_axes must be perpendicular to the beam_vector and to each other")

        self.side_axes = (u, v)

        half = np.broadcast_to(np.asarray(half_width_deg, dtype=float), (2,))
        if not (np.all(half > 0) and np.all(half < 90.0) and pixel_size_deg > 0):
            raise ValueError(
                f"half_width_deg must be between 0 and 90 and pixel_size_deg positive, not {half_width_deg}, "
                f"{pixel_size_deg}"
            )

        self.half_width_deg = tuple(float(h) for h in half)
        self.pixel_size_deg = float(pixel_size_deg)
        self.pixel_size = np.deg2rad(self.pixel_size_deg)  # [radian]
        self.shape = tuple(int(np.ceil(2.0 * np.deg2rad(h) / self.pixel_size - 1e-9)) for h in half)
        self.nr_pixels = self.shape[0] * self.shape[1]

        # edges of the pixels [radian], centred on the axis
        self.x_edges = (np.arange(self.shape[0] + 1) - 0.5 * self.shape[0]) * self.pixel_size
        self.y_edges = (np.arange(self.shape[1] + 1) - 0.5 * self.shape[1]) * self.pixel_size

        if max(abs(self.x_edges).max(), abs(self.y_edges).max()) >= 0.5 * np.pi:
            raise ValueError("the map must be within 90 deg of the beam's axis")

        self.pixel_radius = self.pixel_size / np.sqrt(2.0)  # from a pixel's centre to its corners, near the axis

        # the beam's shape, for in_beam: a circle, a square, or not given (the whole grid)
        if beam_radius_deg is not None and beam_side_deg is not None:
            raise TypeError("give beam_radius_deg for a circular beam or beam_side_deg for a square one, not both")
        for name, value in (("beam_radius_deg", beam_radius_deg), ("beam_side_deg", beam_side_deg)):
            if value is not None and not value > 0:
                raise ValueError(f"{name} must be positive, not {value}")
        self.beam_radius_deg = None if beam_radius_deg is None else float(beam_radius_deg)
        self.beam_side_deg = None if beam_side_deg is None else float(beam_side_deg)

    @classmethod
    def from_metadata(cls, metadata, pixel_size_deg, padding_deg=0.0):
        """
        Returns the grid of a beam lightcone's map, from the lightcone's metadata: just covering the beam (a square
        beam's square, or the square around a circular beam), plus padding_deg on each side.

        :param  metadata:       the lightcone's metadata (e.g. the .metadata of the particles placed)
        :type   metadata:       dict
        :param  pixel_size_deg: width [deg] of the pixels
        :type   pixel_size_deg: float
        :param  padding_deg:    width [deg] added on each side of the beam
        :type   padding_deg:    float
        """
        from .snapshot_lightcone import SnapshotSquareBeam

        beam_lightcone_types = ("SnapshotBeam", "SnapshotSquareBeam")
        if metadata.get("lightcone_type") not in beam_lightcone_types or metadata.get("beam_vector") is None:
            raise ValueError(f"a map of a beam needs a beam lightcone's metadata, not {metadata.get('lightcone_type')}")

        side = metadata.get("ang_side_length_deg")
        rotation = metadata.get("square_rotation_deg") or 0.0
        half = 0.5 * float(side) if side is not None else float(metadata["ang_radius_deg"])
        axes = SnapshotSquareBeam.side_axes_of(metadata["beam_vector"], rotation)
        shape = {"beam_side_deg": float(side)} if side is not None else {"beam_radius_deg": half}
        return cls(metadata["beam_vector"], half + padding_deg, pixel_size_deg, side_axes=axes, **shape)

    def __repr__(self):  # noqa: D105
        return (
            f"beam grid {self.shape[0]} x {self.shape[1]} of {self.pixel_size_deg:g} deg pixels along "
            f"{tuple(round(float(x), 4) for x in self.beam_vector)}"
            + (f", beam radius {self.beam_radius_deg:g} deg" if self.beam_radius_deg is not None else "")
            + (f", beam side {self.beam_side_deg:g} deg" if self.beam_side_deg is not None else "")
        )

    def __eq__(self, other):  # noqa: D105
        return (
            isinstance(other, BeamGridGeometry)
            and other.shape == self.shape
            and np.isclose(other.pixel_size_deg, self.pixel_size_deg, rtol=1e-12)
            and np.allclose(other.beam_vector, self.beam_vector, atol=1e-12)
            and all(np.allclose(a, b, atol=1e-12) for a, b in zip(other.side_axes, self.side_axes))
            and (other.beam_radius_deg, other.beam_side_deg) == (self.beam_radius_deg, self.beam_side_deg)
        )

    __hash__ = None

    @property
    def pixel_area(self):
        """
        The solid angle [steradian] of each pixel.

        For the on-sky vector given by (tan x, tan y, 1), the solid angle within tan x < a and tan y < b is
        arctan(a b / sqrt(1 + a^2 + b^2)) plus terms that cancel out.
        """
        a, b = np.tan(self.x_edges)[:, None], np.tan(self.y_edges)[None, :]
        corner = np.arctan(a * b / np.sqrt(1.0 + a**2 + b**2))
        return corner[1:, 1:] - corner[:-1, 1:] - corner[1:, :-1] + corner[:-1, :-1]

    @property
    def npix(self):
        """Returns maps side length in number of whole pixels (nr_pixels is the total number of pixels in the map)."""
        return max(self.shape)

    def check_fillable(self):
        """
        Refuse a grid where npix > MAX_GRID_NPIX.

        Maps covering a large area of with a higher resolution should be made of several smaller maps instead.
        """
        if self.npix > MAX_GRID_NPIX:
            width = max(2.0 * h for h in self.half_width_deg)
            raise ValueError(
                f"a beam grid of {self.shape[0]} x {self.shape[1]} pixels is too large to fill with particles: at most "
                f"{MAX_GRID_NPIX} pixels along a side. Use pixels of at least {width / MAX_GRID_NPIX:.3g} deg for this "
                f"{width:g} deg grid, or make several smaller maps of parts of it"
            )

    @property
    def in_beam(self):
        """
        Returns a boolean mask for the pixels, that is True for the pixels whose centres are inside the beam.

        The pixel must fall within the radius of a circular beam or within the square footprint of a square beam.
        If the beams shape is not defined then True for all pixels in the grid.
        Pixels outside a beam get only the parts of kernels of particles near the beams edge asthe lightcone has no
        particles beyond it.
        """
        xc, yc = np.meshgrid(self.x_centres, self.y_centres, indexing="ij")
        # square beam
        if self.beam_side_deg is not None:
            half = 0.5 * np.deg2rad(self.beam_side_deg)
            return (np.abs(xc) <= half) & (np.abs(yc) <= half)
        # circular beam
        if self.beam_radius_deg is not None:
            # the angle of a pixel centre (tan x, tan y, 1) from the axis
            return np.arctan(np.hypot(np.tan(xc), np.tan(yc))) <= np.deg2rad(self.beam_radius_deg)

        return np.ones(self.shape, dtype=bool)

    @property
    def x_centres(self):
        """Angles x [radian] of the centres of the pixels' columns."""
        return 0.5 * (self.x_edges[1:] + self.x_edges[:-1])

    @property
    def y_centres(self):
        """Angles y [radian] of the centres of the pixels' rows."""
        return 0.5 * (self.y_edges[1:] + self.y_edges[:-1])

    def frame(self, coordinates):
        """
        Returns directions or on-sky coordinates (vector) relative to the observer as unit vectors in the beam's frame
        (along u, v, b).

        :param  coordinates:    positions relative to the observer, shape (N, 3)
        :type   coordinates:    unyt.unyt_array or numpy.ndarray
        """
        if hasattr(coordinates, "units"):
            coordinates = np.asarray(coordinates.to_value(unyt.Mpc))
        frame = coordinates @ np.column_stack([self.side_axes[0], self.side_axes[1], self.beam_vector])
        norm = np.sqrt(np.sum(frame**2, axis=1))[:, None]
        with np.errstate(invalid="ignore"):
            frame = frame / norm

        return np.where(norm > 0, frame, np.array([0.0, 0.0, 1.0]))

    def angles_of(self, coordinates):
        """
        Returns the angles (x, y) [radian] of the coordinates.

        :param  coordinates:    positions relative to the observer, shape (N, 3)
        :type   coordinates:    unyt.unyt_array or numpy.ndarray
        """
        frame = self.frame(coordinates)
        return np.arctan2(frame[:, 0], frame[:, 2]), np.arctan2(frame[:, 1], frame[:, 2])

    def attributes(self):
        """Returns the map's geometry as attributes."""
        return {
            "geometry": "beam grid",
            "beam_vector": self.beam_vector,
            "side_axes": np.array(self.side_axes),
            "half_width_deg": np.array(self.half_width_deg),
            "pixel_size_deg": self.pixel_size_deg,
            "beam_radius_deg": "none" if self.beam_radius_deg is None else self.beam_radius_deg,
            "beam_side_deg": "none" if self.beam_side_deg is None else self.beam_side_deg,
        }

    def check_lightcone(self, metadata):
        """
        Refuse particles from a lightcone that isn't a beam of if the beam is not aligned along the same axis.

        :param  metadata:   the lightcone's metadata
        :type   metadata:   dict
        """
        beam_lightcone_types = ("SnapshotBeam", "SnapshotSquareBeam")
        lightcone_type = metadata.get("lightcone_type")
        if lightcone_type is not None and lightcone_type not in beam_lightcone_types:
            raise ValueError(
                f"a map from a beam is made of a beam lightcone ({', '.join(beam_lightcone_types)}), not a "
                f"{lightcone_type}, make a HEALPix map instead"
            )
        beam = metadata.get("beam_vector")
        if beam is not None:
            beam = np.asarray(beam, dtype=float) / np.linalg.norm(beam)
            if not np.allclose(beam, self.beam_vector, atol=1e-9):
                raise ValueError(f"the particles are of a beam along {beam.tolist()}, not the map's {self!r}")

    def deposit(self, map_values, coordinates, values, angular_hsml=None, projected=None, chunk_size=None):
        """
        Add (in place) the values of particles, smoothed with the projected SPH kernel, to the map.

        Particles without smoothing lengths (or smoothing=False) and whose search radius (projected.gamma times their
        angular smoothing length) is smaller than a pixel's half diagonal add all of their value to the pixel whose
        centre is closest to their position on the sky.

        The remaining particles are smoothed over the pixels whose centres are within their search radius. The particles
        values added to each pixel in the search radius is weighted by the projected kernel values the pixel centres.
        Each particle's weights are normalised over all of pixels within the search radius, including the pixels the
        grid would have beyond its edges.

        :param  map_values:     the map, shape (nx, ny), updated in place
        :type   map_values:     numpy.ndarray
        :param  coordinates:    positions of the particles relative to the observer, shape (N, 3)
        :type   coordinates:    unyt.unyt_array or numpy.ndarray
        :param  values:         value each particle adds to the map, shape (N,)
        :type   values:         numpy.ndarray
        :param  angular_hsml:   angular smoothing lengths [radian], shape (N,). If None, no smoothing
        :type   angular_hsml:   numpy.ndarray
        :param  projected:      the projected kernel, needed with angular_hsml
        :type   projected:      swiftlet.sph_kernels.ProjectedKernel
        :param  chunk_size:     not used (the grid's deposit needs no chunks), for the same call as HealpixGeometry
        :type   chunk_size:     int
        """
        self.check_fillable()  # check grid is correct size
        frame = np.ascontiguousarray(self.frame(coordinates))
        values = np.ascontiguousarray(values, dtype=float)
        if angular_hsml is None:
            search_radius = np.zeros(len(values))
            angular_hsml = np.ones(len(values))
            table, table_step = np.zeros(2), 1.0
        else:
            if projected is None:
                raise TypeError("the beam grid needs the projected kernel to smooth the particles")
            angular_hsml = np.ascontiguousarray(angular_hsml, dtype=float)
            search_radius = projected.gamma * angular_hsml
            table = np.ascontiguousarray(projected.interp.y, dtype=float)
            table_step = float(projected.interp.x[1] - projected.interp.x[0])
        _deposit_grid(
            map_values,
            frame,
            values,
            search_radius,
            angular_hsml,
            float(self.x_edges[0]),
            float(self.y_edges[0]),
            float(self.pixel_size),
            float(self.pixel_radius),
            table,
            table_step,
        )


def _kernel_at(u, table, table_step):
    """
    Returns the projected kernel at point u.

    :param  u:          the distance over the smoothing length
    :type   u:          float
    :param  table:      the projected kernel at 0, table_step, 2 table_step, ... gamma
    :type   table:      numpy.ndarray
    :param  table_step: the step of the table in u
    :type   table_step: float
    """
    k = u / table_step
    i = int(k)
    if i >= len(table) - 1:
        return 0.0
    return table[i] + (k - i) * (table[i + 1] - table[i])


def _deposit_particles(
    map_values,
    frame,
    values,
    search_radius,
    angular_hsml,
    x0,
    y0,
    step,
    single_radius,
    table,
    table_step,
    first,
    interval,
):
    """
    Add every particle to a beam grid map in set intervals.

    :param  map_values:     the map, shape (nx, ny), updated in place
    :type   map_values:     numpy.ndarray
    :param  frame:          directions of the particles in the beam's frame (u, v, b), unit vectors, shape (N, 3)
    :type   frame:          numpy.ndarray
    :param  values:         value of each particle, shape (N,)
    :type   values:         numpy.ndarray
    :param  search_radius:  angular radius [radian] within which each particle updates pixels (gamma times
                            its angular smoothing length)
    :type   search_radius:  numpy.ndarray
    :param  angular_hsml:   angular smoothing length [radian] of each particle
    :type   angular_hsml:   numpy.ndarray
    :param  x0:             angle x [radian] of the grid's first edge
    :type   x0:             float
    :param  y0:             angle y [radian] of the grid's first edge
    :type   y0:             float
    :param  step:           width of the pixels [radian]
    :type   step:           float
    :param  single_radius:  particles with a smaller search radius add all of their value to their own pixel
    :type   single_radius:  float
    :param  table:          the projected kernel's table, see _kernel_at
    :type   table:          numpy.ndarray
    :param  table_step:     the step of the table
    :type   table_step:     float
    :param  first:          the first particle
    :type   first:          int
    :param  interval:       the interval between the particles added (e.g. the number of threads)
    :type   interval:       int
    """
    nx, ny = map_values.shape
    for p in range(first, len(values), interval):
        pu, pv, pb = frame[p, 0], frame[p, 1], frame[p, 2]
        if pb <= 0.0:  # behind the observer, off the map
            continue

        i0 = int(np.floor((np.arctan2(pu, pb) - x0) / step))
        j0 = int(np.floor((np.arctan2(pv, pb) - y0) / step))

        if search_radius[p] < single_radius:
            if 0 <= i0 < nx and 0 <= j0 < ny:
                map_values[i0, j0] += values[p]
            continue
        span = int(1.2 * search_radius[p] / step) + 2
        width = 2 * span + 1

        # tan of the angles of the columns and rows around the particle
        ta = np.zeros(width)
        tb = np.zeros(width)
        a_ok = np.zeros(width, dtype=np.bool_)
        b_ok = np.zeros(width, dtype=np.bool_)

        for d in range(width):
            xc = x0 + (i0 - span + d + 0.5) * step
            yc = y0 + (j0 - span + d + 0.5) * step

            if abs(xc) < 0.5 * np.pi:
                ta[d] = np.tan(xc)
                a_ok[d] = True

            if abs(yc) < 0.5 * np.pi:
                tb[d] = np.tan(yc)
                b_ok[d] = True

        weights = np.zeros((width, width))
        total = 0.0
        max_chord = 2.0 * np.sin(0.5 * min(search_radius[p], np.pi))

        # the kernel at every pixel centre within its search radius, on and beyond the map
        for di in range(width):
            if not a_ok[di]:
                continue

            a = ta[di]
            for dj in range(width):
                if not b_ok[dj]:
                    continue

                b = tb[dj]
                inv = 1.0 / np.sqrt(1.0 + a * a + b * b)
                du, dv, db = a * inv - pu, b * inv - pv, inv - pb
                chord = np.sqrt(du * du + dv * dv + db * db)

                if chord < max_chord:
                    w = _kernel_at(2.0 * np.arcsin(0.5 * chord) / angular_hsml[p], table, table_step)
                    weights[di, dj] = w
                    total += w

        if total <= 0.0:  # no pixel centre within its search radius
            if 0 <= i0 < nx and 0 <= j0 < ny:
                map_values[i0, j0] += values[p]
            continue

        # the part on the map
        scale = values[p] / total
        for di in range(2 * span + 1):
            i = i0 - span + di
            if 0 <= i < nx:
                for dj in range(2 * span + 1):
                    j = j0 - span + dj
                    if 0 <= j < ny and weights[di, dj] > 0.0:
                        map_values[i, j] += scale * weights[di, dj]


if _HAVE_NUMBA:
    _kernel_at = njit(cache=True, fastmath=True)(_kernel_at)
    _deposit_particles = njit(cache=True, fastmath=True)(_deposit_particles)

    @njit(parallel=True, cache=True, fastmath=True)
    def _deposit_threads(
        map_values,
        frame,
        values,
        search_radius,
        angular_hsml,
        x0,
        y0,
        step,
        single_radius,
        table,
        table_step,
        nr_threads,
    ):
        """
        Add the particles to a beam grid map on nr_threads, each with its own copy of the map.

        :param  map_values:     the map, shape (nx, ny), updated in place
        :type   map_values:     numpy.ndarray
        :param  frame:          directions of the particles in the beam's frame, see _deposit_particles
        :type   frame:          numpy.ndarray
        :param  values:         value of each particle
        :type   values:         numpy.ndarray
        :param  search_radius:  angular radius [radian] within which each particle updates pixels
        :type   search_radius:  numpy.ndarray
        :param  angular_hsml:   angular smoothing length [radian] of each particle
        :type   angular_hsml:   numpy.ndarray
        :param  x0:             angle x [radian] of the grid's first edge
        :type   x0:             float
        :param  y0:             angle y [radian] of the grid's first edge
        :type   y0:             float
        :param  step:           width of the pixels [radian]
        :type   step:           float
        :param  single_radius:  particles with a smaller search radius add all of their value to their own pixel
        :type   single_radius:  float
        :param  table:          the projected kernel's table, see _kernel_at
        :type   table:          numpy.ndarray
        :param  table_step:     the step of the table
        :type   table_step:     float
        :param  nr_threads:     number of threads
        :type   nr_threads:     int
        """
        local = np.zeros((nr_threads,) + map_values.shape)
        for t in prange(nr_threads):
            _deposit_particles(
                local[t],
                frame,
                values,
                search_radius,
                angular_hsml,
                x0,
                y0,
                step,
                single_radius,
                table,
                table_step,
                t,
                nr_threads,
            )
        for t in range(nr_threads):
            map_values += local[t]


def _deposit_grid(
    map_values, frame, values, search_radius, angular_hsml, x0, y0, step, single_radius, table, table_step
):
    """
    Add particles to a beam grid map: with numba on the threads SWIFTLET may use, otherwise in Python (slowly).

    :param  map_values:     the map, shape (nx, ny), updated in place
    :type   map_values:     numpy.ndarray
    :param  frame:          directions of the particles in the beam's frame, see _deposit_particles
    :type   frame:          numpy.ndarray
    :param  values:         value of each particle
    :type   values:         numpy.ndarray
    :param  search_radius:  angular radius [radian] within which each particle updates pixels
    :type   search_radius:  numpy.ndarray
    :param  angular_hsml:   angular smoothing length [radian] of each particle
    :type   angular_hsml:   numpy.ndarray
    :param  x0:             angle x [radian] of the grid's first edge
    :type   x0:             float
    :param  y0:             angle y [radian] of the grid's first edge
    :type   y0:             float
    :param  step:           width of the pixels [radian]
    :type   step:           float
    :param  single_radius:  particles with a smaller search radius add all of their value to their own pixel
    :type   single_radius:  float
    :param  table:          the projected kernel's table, see _kernel_at
    :type   table:          numpy.ndarray
    :param  table_step:     the step of the table
    :type   table_step:     float
    """
    if len(values) == 0:
        return
    if not _HAVE_NUMBA:
        _deposit_particles(
            map_values, frame, values, search_radius, angular_hsml, x0, y0, step, single_radius, table, table_step, 0, 1
        )
        return
    from .threads import limit_numba_threads

    nr_threads = max(1, min(limit_numba_threads(), len(values)))
    if nr_threads == 1:
        _deposit_particles(
            map_values, frame, values, search_radius, angular_hsml, x0, y0, step, single_radius, table, table_step, 0, 1
        )
    else:
        _deposit_threads(
            map_values,
            frame,
            values,
            search_radius,
            angular_hsml,
            x0,
            y0,
            step,
            single_radius,
            table,
            table_step,
            nr_threads,
        )


def geometry_from_attributes(attrs):
    """
    Returns the geometry of a map written by SnapshotLightconeMap.write, from the map's attributes.

    :param  attrs:  the attributes of the map's dataset
    :type   attrs:  dict
    """

    def text(value):
        return value.decode() if isinstance(value, bytes) else str(value)

    kind = text(attrs.get("geometry", "HEALPix"))
    if kind == "HEALPix":
        return HealpixGeometry(int(attrs["nside"]), nest=text(attrs["ordering"]) == "NEST")
    if kind == "beam grid":

        def number_or_none(name):
            value = attrs.get(name, "none")
            return None if text(value) == "none" else float(value)

        return BeamGridGeometry(
            attrs["beam_vector"],
            tuple(attrs["half_width_deg"]),
            float(attrs["pixel_size_deg"]),
            side_axes=tuple(attrs["side_axes"]),
            beam_radius_deg=number_or_none("beam_radius_deg"),
            beam_side_deg=number_or_none("beam_side_deg"),
        )
    raise ValueError(f"unknown map geometry {kind!r}")


def _deposit_smoothed(map_values, geometry, vectors, values, angular_hsml, projected, particles):
    """
    Spread particles over the pixels within their search radius.

    The pixels of each particle are found one particle at a time (due to healpy's query_disc), then the kernel is
    evaluated and normalised for all of them at once.

    :param  map_values:     the map, updated in place
    :type   map_values:     numpy.ndarray
    :param  geometry:       the map's pixels
    :type   geometry:       HealpixGeometry
    :param  vectors:        directions of all the particles, unit vectors, shape (N, 3)
    :type   vectors:        numpy.ndarray
    :param  values:         value of every particle, shape (N,)
    :type   values:         numpy.ndarray
    :param  angular_hsml:   angular smoothing lengths [radian] of every particle, shape (N,)
    :type   angular_hsml:   numpy.ndarray
    :param  projected:      the projected kernel
    :type   projected:      swiftlet.sph_kernels.ProjectedKernel
    :param  particles:      indices of the particles to spread
    :type   particles:      numpy.ndarray
    """
    pixel_parts, angle_parts, owner_parts = [], [], []
    for i, particle in enumerate(particles):
        pixels, angles = geometry.pixels_within(vectors[particle], projected.gamma * angular_hsml[particle])
        pixel_parts.append(pixels)
        angle_parts.append(angles)
        owner_parts.append(np.full(len(pixels), i))
    pixels = np.concatenate(pixel_parts)
    owner = np.concatenate(owner_parts)
    weights = projected(np.concatenate(angle_parts) / angular_hsml[particles][owner])

    # normalise each particle's weights so it sums to one.
    # particles with no weight (no pixel centre inside its search radius, or all at its very edge) adds its value to
    # only 1 pixel
    total = np.bincount(owner, weights=weights, minlength=len(particles))

    empty = total <= 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        added = values[particles][owner] * weights / total[owner]
    _add_to_map(map_values, pixels[~empty[owner]], added[~empty[owner]])
    if np.any(empty):
        _add_to_map(map_values, geometry.pixel_of(vectors[particles[empty]]), values[particles[empty]])


def deposit_healpix(
    map_values, geometry, vectors, values, angular_hsml=None, projected=None, chunk_size=None, progress=False
):
    """
    Add the values of particles to a HEALPix map, in place, smoothed by a projected SPH kernel.

    Particles whose search radius (kernel.gamma times their angular smoothing length) is smaller than the largest
    pixel radius add all of their value to their own pixel.
    The remaining particles are spread over the pixels whose centres are within their search radius, weighted by the
    projected kernel at the pixel centres. Particles without smoothing lengths (i.e. dark matter) adds their values to
    the pixel who's centre is closest to the particle.

    :param  map_values:         the map, its values in the units of values, shape (geometry.npix,), updated in place
    :type   map_values:         numpy.ndarray
    :param  geometry:           the map's pixels
    :type   geometry:           HealpixGeometry
    :param  vectors:            directions of the particles, unit vectors, shape (N, 3)
    :type   vectors:            numpy.ndarray
    :param  values:             value each particle adds to the map, shape (N,)
    :type   values:             numpy.ndarray
    :param  angular_hsml:       angular smoothing lengths [radian], shape (N,). If None, no smoothing
    :type   angular_hsml:       numpy.ndarray
    :param  projected:          the projected kernel, needed with angular_hsml
    :type   projected:          swiftlet.sph_kernels.ProjectedKernel
    :param  chunk_size:         number of smoothed particles weighted at once. If None, DEPOSIT_CHUNK_SIZE
    :type   chunk_size:         int
    :param  progress:           if true show a tqdm progress bar for adding pixels to map
    :type   progress:           bool
    """
    if progress:
        from tqdm import tqdm

        progress_bar = tqdm
    else:
        progress_bar = lambda x: x
    values = np.asarray(values, dtype=float)

    if angular_hsml is None:
        single = np.ones(len(values), dtype=bool)
    else:
        if projected is None:
            raise TypeError("deposit_healpix needs the projected kernel to smooth the particles")
        angular_hsml = np.asarray(angular_hsml, dtype=float)
        single = projected.gamma * angular_hsml < geometry.pixel_radius

    # particles smaller than a pixel add all of their value to a single own pixel
    if np.any(single):
        _add_to_map(map_values, geometry.pixel_of(vectors[single]), values[single])

    # spread pareticle values over pixels within the search radius, a chunk of particles at a time
    smoothed = np.flatnonzero(~single)
    chunk_size = DEPOSIT_CHUNK_SIZE if chunk_size is None else int(chunk_size)
    for start in progress_bar(range(0, len(smoothed), chunk_size)):
        _deposit_smoothed(
            map_values, geometry, vectors, values, angular_hsml, projected, smoothed[start : start + chunk_size]
        )


def _projected_kernel(kernel, simulation, metadata):
    """
    Returns the projected kernel to smooth with.

    :param  kernel:     the kernel (a name, SPHKernel or ProjectedKernel), or None for the simulation's
    :type   kernel:     str or SPHKernel or swiftlet.sph_kernels.ProjectedKernel
    :param  simulation: the simulation, to read its kernel from
    :type   simulation: swiftlet.Simulation
    :param  metadata:   the lightcone's metadata, to find the simulation from
    :type   metadata:   dict
    """
    if isinstance(kernel, ProjectedKernel):
        return kernel
    if kernel is not None:
        return ProjectedKernel(get_kernel(kernel))
    if simulation is None:
        if not metadata or metadata.get("boxsize_resolution") is None:
            raise ValueError(
                "smoothing needs the simulation's SPH kernel, give kernel= (e.g. 'quartic_spline' or 'wendland_c2'), "
                "simulation=, or particles with the lightcone's metadata"
            )
        from .simulation_suites import Simulation

        simulation = Simulation.from_label(
            metadata["boxsize_resolution"],
            metadata["simulation_name"],
            simulation_suite_name=metadata.get("simulation_suite_name"),
        )
    return ProjectedKernel(kernel_of_simulation(simulation))


def _comparable(value):
    """Returns a metadata value in a form that compares the same however it was stored (lists, arrays, numbers)."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_comparable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _storable_units(units):
    """
    Returns the units a map is stored with.

    Use the given units if they can be written and read back, otherwise use the preferred units (PREFERRED_UNITS).

    :param  units:  the units of the values added to the map
    :type   units:  unyt.Unit
    """
    try:
        if unyt.Unit(str(units)) == units:
            return unyt.Unit(str(units))
    except (unyt.exceptions.UnitParseError, KeyError, ValueError, AttributeError):
        pass
    preferred = PREFERRED_UNITS.get(units.dimensions)
    return unyt.Unit(preferred) if preferred is not None else units.get_cgs_equivalent()


def list_maps(filename):
    """
    Returns the names of the maps written by SnapshotLightconeMap.write in a .hdf5 file.

    :param  filename:   the HDF5 file
    :type   filename:   str
    """
    import h5py

    names = []
    with h5py.File(filename, "r") as infile:

        def visit(name, obj):
            if isinstance(obj, h5py.Dataset) and "geometry" in obj.attrs and "added" in obj.attrs:
                names.append(name)

        infile.visititems(visit)
    return names


def make_healpix_map(
    particles,
    ptype,
    value_function,
    nside,
    smooth=True,
    kernel=None,
    simulation=None,
    nest=False,
    initial_map=None,
    chunk_size=None,
):
    """
    Returns a HEALPix map of the particles from a SnapshotAllSky lightcone or a beam.

    Each particle adds value_function(particle_data, ptype) to the map. With smooth=True each particle is spread over
    the pixels within its search radius  (gamma times its angular smoothing length), at its angular smoothing length.

    The SPH kernel is the one given by kernel, otherwise the one the simulation was run with, read from one of its
    snapshots (HydroScheme/Kernel function): simulation's, or that of the simulation in the particles' metadata.

    A MapCoverageWarning is raised if a beam is used and it's footprint is less than 45% of the sky, using a beam to
    fill a all-sky HEALPix map is not advised as 1) if the beams on-sky area is too small it will not be visible and 2)
    it is inefficient as the pixels not within the beams area are still held in memory.

    Returns the map as a unyt array in the units of the values, shape (12 nside^2,): the sum of the values in each
    pixel.

    :param  particles:      particles from a SnapshotAllSky lightcone, or of a beam as a LightconeOutput of one
                            particle type, or of several, {particle type: particle data}
    :type   particles:      swiftlet.snapshot_lightcone.LightconeOutput
    :param  ptype:          the particle type, e.g. "PartType0"
    :type   ptype:          str
    :param  value_function: function returning the value each particle adds to the map (a unyt array, one value per
                            particle), given the particle data and the particle type, e.g.
                            lambda data, ptype: data["Masses"]
    :type   value_function: callable
    :param  nside:          HEALPix resolution of the map
    :type   nside:          int
    :param  smooth:         If True, smooth the particles with the SPH kernel (they need SmoothingLengths), otherwise
                            add each to its own pixel
    :type   smooth:         bool
    :param  kernel:         the SPH kernel: its name ("quartic_spline", "wendland_c2" or SWIFT's name of it), an
                            SPHKernel or a ProjectedKernel. If None, the simulation's
    :type   kernel:         str or SPHKernel or swiftlet.sph_kernels.ProjectedKernel
    :param  simulation:     the simulation, to read its SPH kernel from. If None, from the particles' metadata
    :type   simulation:     swiftlet.Simulation
    :param  nest:           If True, the nested pixel ordering, otherwise ring
    :type   nest:           bool
    :param  initial_map:    a map to add the particles to (it is not changed), in units the values can be converted
                            to. If None, an empty map
    :type   initial_map:    unyt.unyt_array
    :param  chunk_size:     number of smoothed particles weighted at once. If None, DEPOSIT_CHUNK_SIZE
    :type   chunk_size:     int
    """
    lightcone_map = SnapshotLightconeMap(nside, nest=nest, kernel=kernel, simulation=simulation)
    lightcone_map.add(particles, ptype, value_function, smooth=smooth, chunk_size=chunk_size)
    if initial_map is not None:
        npix = lightcone_map.geometry.npix
        if np.shape(initial_map) != (npix,):
            raise ValueError(f"initial_map has shape {np.shape(initial_map)}, not ({npix},) for nside {nside}")
        if hasattr(initial_map, "units"):
            lightcone_map.values += initial_map.to_value(lightcone_map.units)
        else:
            lightcone_map.values += np.asarray(initial_map, dtype=float)
    return lightcone_map.map


def make_beam_map(
    particles,
    ptype,
    value_function,
    pixel_size_deg=None,
    geometry=None,
    padding_deg=0.0,
    smooth=True,
    kernel=None,
    simulation=None,
):
    """
    Returns a map of the particles from a beam lightcone (SnapshotBeam or SnapshotSquareBeam) on a grid in the angles
    from the beam's axis as a LightconeMap.

    If a  pixel size (pixel_size_deg) is given the grid is created with that resolution, otherwise the grid is created
    from the particles' metadata (BeamGridGeometry.from_metadata).
    The output map is the LightconeMap's .map, (has shape (nx, ny)), with x and y the angles along the beam's
    transverse axes (geometry.x_centres, y_centres), and .per_steradian() the values per steradian.

    IMPORTANT: A lightcone holds only the particles inside its beam, so the pixels near the beam's edge miss the parts
    of the kernels of particles just outside it.

    :param  particles:      particles of a beam lightcone: a LightconeOutput of one particle type, or of several
    :type   particles:      swiftlet.snapshot_lightcone.LightconeOutput
    :param  ptype:          the particle type, e.g. "PartType0"
    :type   ptype:          str
    :param  value_function: function returning the value each particle adds to the map, see make_healpix_map
    :type   value_function: callable
    :param  pixel_size_deg: width [deg] of the pixels, with the grid from the particles' metadata
    :type   pixel_size_deg: float
    :param  geometry:       the grid, in place of pixel_size_deg
    :type   geometry:       BeamGridGeometry
    :param  padding_deg:    width [deg] added on each side of the beam, with the grid from the particles' metadata
    :type   padding_deg:    float
    :param  smooth:         If True, smooth the particles with the SPH kernel, otherwise add each to its own pixel
    :type   smooth:         bool
    :param  kernel:         the SPH kernel, see make_healpix_map. If None, the simulation's
    :type   kernel:         str or SPHKernel or swiftlet.sph_kernels.ProjectedKernel
    :param  simulation:     the simulation, to read its SPH kernel from. If None, from the particles' metadata
    :type   simulation:     swiftlet.Simulation
    """
    if (geometry is None) == (pixel_size_deg is None):
        raise TypeError("give pixel_size_deg (for a grid just covering the beam) or geometry, not both")

    if geometry is None:
        data = particles[ptype] if ptype in particles else particles
        metadata = dict(getattr(data, "metadata", None) or getattr(particles, "metadata", None) or {})
        geometry = BeamGridGeometry.from_metadata(metadata, pixel_size_deg, padding_deg=padding_deg)

    report_rss("loaded BeamGridGeometry")

    lightcone_map = SnapshotLightconeMap(geometry=geometry, kernel=kernel, simulation=simulation)
    report_rss("defined SnapshotLightconeMap, start adding particles to map ....")

    return lightcone_map.add(particles, ptype, value_function, smooth=smooth)


# the lightcone settings that must match for particles to come from the same lightcone
SAME_LIGHTCONE_NAMES = (
    "lightcone_type",
    "boxsize_resolution",
    "simulation_name",
    "simulation_suite_name",
    "orientation_seed",
    "orientation_lock",
    "orientation_table_fingerprint",
    "observer_position",
    "observer_corner",
    "observer_cell_shift",
    "skip_snipshots",
    "snapshot_only_properties",
)


class SnapshotLightconeMap:
    """
    A map of snapshot lightcone particles: a HEALPix map of a SnapshotAllSky lightcone (or of a beam covering at least
    a quarter of the sky), or a grid of pixels over a beam (BeamGridGeometry) of a SnapshotBeam or SnapshotSquareBeam.

    Each call places the particles (for one particle type) of an SnapshotAllSky lightcone into the map. The map keeps
    track of what was added:

    -   particle types
    -   redshift ranges
    -   numbers of particles
    -   sums of the particle values
    -   lightcone's metadata

    IMPORTANT: particles from two different lightcones cannot be added to the same map using this class.

    The values added to the map are kept in the units of the first values added. Units that can't be written are
    converted to the preferred units (Msun, Mpc or K for a mass, length or temperature) or their CGS equivalent.

    The map can be written to an HDF5 file and read back, to add to it later.

    .. code-block:: python

        mass_map = SnapshotLightconeMap(nside=512)
        for shell in ((0.0, 0.1), (0.1, 0.2)):
            gas = all_sky.place_snapshot_particles_in_shell(shell, ["Masses"], "PartType0")
            mass_map.add(gas, "PartType0", lambda data, ptype: data["Masses"])
        mass_map.write("maps.hdf5", "GasMass")

        mass_map = SnapshotLightconeMap.read("maps.hdf5", "GasMass")   # to add more shells later

        # a map of a beam, with 0.01 deg pixels just covering it
        beam_map = SnapshotLightconeMap(geometry=BeamGridGeometry.from_metadata(beam.lightcone_metadata(), 0.01))

    """

    _check_size = True  # refuse a geometry too large to fill with particles (see read)

    def __init__(self, nside=None, nest=False, kernel=None, simulation=None, units=None, geometry=None):
        """
        :param  nside:      HEALPix resolution of an all-sky map (not with geometry)
        :type   nside:      int
        :param  nest:       If True, the nested pixel ordering of an all-sky map, otherwise ring
        :type   nest:       bool
        :param  kernel:     the SPH kernel to smooth with. Pass its name, an SPHKernel or a ProjectedKernel.
                            If None, the SPH kernel is found from the simulation HydroScheme attributes when particles
                            are first smoothed.
        :type   kernel:     str or SPHKernel or swiftlet.sph_kernels.ProjectedKernel
        :param  simulation: the simulation, to read its SPH kernel from. If None, from the particles' metadata
        :type   simulation: swiftlet.Simulation
        :param  units:      units of the map. If None, those of the first values added
        :type   units:      str or unyt.Unit
        :param  geometry:   the map's pixels, a HealpixGeometry or BeamGridGeometry, in place of nside
        :type   geometry:   HealpixGeometry or BeamGridGeometry
        """
        if (geometry is None) == (nside is None):
            raise TypeError("give nside for an all-sky HEALPix map, or geometry (e.g. a BeamGridGeometry), not both")
        self.geometry = HealpixGeometry(nside, nest=nest) if geometry is None else geometry

        if self._check_size:
            self.geometry.check_fillable()

        self.values = np.zeros(self.geometry.shape, dtype=float)
        self.units = None if units is None else _storable_units(unyt.Unit(units))

        self._projected = kernel if isinstance(kernel, ProjectedKernel) else None
        self.kernel = None if kernel is None else (self._projected.kernel if self._projected else get_kernel(kernel))

        self.simulation = simulation
        self.metadata = None  # the lightcone's settings, from the first particles with metadata

        self.added = []  # one dict per call to add: particle type, redshift range, particles, sum of values, smoothed

    @property
    def nside(self):
        """HEALPix resolution of an all-sky map, None for a map of a beam."""
        return getattr(self.geometry, "nside", None)

    @property
    def nest(self):
        """True for the nested pixel ordering of an all-sky map, False for ring (and for a map of a beam)."""
        return getattr(self.geometry, "nest", False)

    @property
    def map(self):
        """Returns a copy of the map and the sum of the values in each pixel."""
        return unyt.unyt_array(self.values.copy(), self.units or "dimensionless")

    def per_steradian(self):
        """Returns the map divided by the pixels' areas: the values per steradian, as a unyt array."""
        return self.map / unyt.unyt_array(self.geometry.pixel_area, "sr")

    @property
    def particle_types(self):
        """Returns the particle types added, in the order they were first added."""
        return list(dict.fromkeys(entry["particle_type"] for entry in self.added))

    def _check_lightcone(self, metadata):
        """
        Keep the lightcone's metadata from the first particles with metadata, and refuse particles from another
        lightcone, i.e. that have different metadata.

        :param  metadata:   the metadata of the particles added
        :type   metadata:   dict
        """
        if not metadata:
            return

        if self.metadata is None:
            self.geometry.check_lightcone(metadata)
            self.metadata = {k: v for k, v in metadata.items() if k not in ("redshift_range", "version")}
            return

        different = [
            name
            for name in SAME_LIGHTCONE_NAMES
            if name in metadata and _comparable(metadata[name]) != _comparable(self.metadata.get(name))
        ]

        if different:
            raise ValueError(
                f"these particles are from another lightcone than the map's: different {', '.join(different)} "
                f"({[metadata[n] for n in different]}, the map's {[self.metadata.get(n) for n in different]})"
            )

    def _check_overlap(self, ptype, z_range):
        """
        Refuse a redshift range of a particle type that overlaps one already added.

        :param  ptype:      the particle type
        :type   ptype:      str
        :param  z_range:    the redshift range added, or None if not known
        :type   z_range:    sequence of two floats
        """
        if z_range is None:
            return
        for entry in self.added:
            done = entry["redshift_range"]
            if entry["particle_type"] == ptype and done is not None and z_range[0] < done[1] and z_range[1] > done[0]:
                raise ValueError(
                    f"{ptype} particles of {z_range[0]} < z < {z_range[1]} overlap those of {done[0]} < z < {done[1]} "
                    "already on the map: give allow_overlap=True to add them anyway"
                )

    def _projected_kernel(self, metadata):
        """
        Returns the projected kernel to smooth with, found once and then kept.

        :param  metadata:   the metadata of the particles, to find the simulation from
        :type   metadata:   dict
        """
        if self._projected is None:
            self._projected = _projected_kernel(self.kernel, self.simulation, metadata)
            self.kernel = self._projected.kernel
        return self._projected

    def add(
        self, particles, ptype, value_function, smooth=True, allow_overlap=False, chunk_size=None, show_progress=False
    ):
        """
        Add the particles of one particle type of the lightcone to the map.

        Returns the map.

        :param  particles:      particles of the lightcone: a LightconeOutput of one particle type, or of several,
                                {particle type: particle data}, as place_snapshot_particles_in_shell returns
        :type   particles:      swiftlet.snapshot_lightcone.LightconeOutput
        :param  ptype:          the particle type, e.g. "PartType0"
        :type   ptype:          str
        :param  value_function: function returning the value each particle adds to the map (a unyt array, one value
                                per particle), given the particle data and the particle type
        :type   value_function: callable
        :param  smooth:         If True, smooth the particles with the SPH kernel (they need SmoothingLengths),
                                otherwise add each to its own pixel
        :type   smooth:         bool
        :param  allow_overlap:  If True, add particles whose redshift range overlaps one of the same particle type
                                already on the map
        :type   allow_overlap:  bool
        :param  chunk_size:     number of smoothed particles weighted at once. If None, DEPOSIT_CHUNK_SIZE
        :type   chunk_size:     int
        :param  show_progress:  if True show a progress bar for particles added to the map.
        :type   show_progress:  bool
        """
        metadata = dict(getattr(particles, "metadata", None) or {})
        data = particles[ptype] if ptype in particles else particles
        metadata = dict(getattr(data, "metadata", None) or metadata)

        self._check_lightcone(metadata)
        z_range = metadata.get("redshift_range")
        z_range = None if z_range is None else [float(z) for z in np.ravel(z_range)]
        if not allow_overlap:
            self._check_overlap(ptype, z_range)

        if "Coordinates" not in data:
            raise KeyError(f"the {ptype} particles have no Coordinates")
        if smooth and "SmoothingLengths" not in data:
            raise KeyError(
                f"the {ptype} particles have no SmoothingLengths to smooth them with (SWIFTLET gives none for dark "
                "matter): give smooth=False"
            )

        # the values to add, one per particle, in the map's units
        values = value_function(data, ptype)
        report_rss("computed particle map values")
        values = values if isinstance(values, unyt.unyt_array) else unyt.unyt_array(values, "dimensionless")
        if values.shape != (len(data["Coordinates"]),):
            raise ValueError(
                f"value_function gave shape {values.shape}, not one value per particle ({len(data['Coordinates'])},)"
            )
        if self.units is None:
            self.units = _storable_units(values.units)
        values = np.asarray(values.to_value(self.units), dtype=float)

        if smooth:
            projected = self._projected_kernel(metadata)
            angular_hsml = get_angular_hsml(data["Coordinates"], data["SmoothingLengths"])
            self.geometry.deposit(self.values, data["Coordinates"], values, angular_hsml, projected, chunk_size)
        else:
            self.geometry.deposit(self.values, data["Coordinates"], values)

        self.added.append(
            {
                "particle_type": ptype,
                "redshift_range": z_range,
                "nr_particles": len(values),
                "sum_of_values": float(np.sum(values)),
                "smoothed": bool(smooth),
            }
        )
        return self

    def add_map(self, other, allow_overlap=False):
        """
        Add another map from the same lightcone to this one.

        The Maps must have the same nside and ordering (e.g. made of other shells, or on other MPI ranks).

        Returns this map.

        :param  other:          the other map
        :type   other:          SnapshotLightconeMap
        :param  allow_overlap:  If True, add it even if it holds redshift ranges of particle types already on this map
        :type   allow_overlap:  bool
        """
        if other.geometry != self.geometry:
            raise ValueError(f"can't add a map of {other.geometry!r} to one of {self.geometry!r}")

        if self.kernel is not None and other.kernel is not None and self.kernel is not other.kernel:
            raise ValueError(f"the maps are smoothed with different kernels: {self.kernel.name}, {other.kernel.name}")

        self._check_lightcone(other.metadata)

        if not allow_overlap:
            for entry in other.added:
                self._check_overlap(entry["particle_type"], entry["redshift_range"])

        if other.units is not None:
            if self.units is None:
                self.units = other.units
            self.values += unyt.unyt_array(other.values, other.units).to_value(self.units)

        self.added.extend(dict(entry) for entry in other.added)

        if self.kernel is None:
            self.kernel, self._projected = other.kernel, other._projected
        return self

    def write(self, filename, name, overwrite=False, compression="gzip"):
        """
        Write the map to an HDF5 file, as the dataset name, with its settings and the lightcone's metadata as its
        attributes.

        The file is created if needed; other maps in it are kept.

        :param  filename:       the HDF5 file
        :type   filename:       str
        :param  name:           name of the map's dataset, e.g. "GasMass" (may hold groups, e.g. "shell_0/GasMass")
        :type   name:           str
        :param  overwrite:      If True, replace a map of that name already in the file
        :type   overwrite:      bool
        :param  compression:    HDF5 compression of the dataset (e.g. "gzip"), or None
        :type   compression:    str
        """
        import h5py

        from .snapshot_lightcone import write_lightcone_metadata

        with h5py.File(filename, "a") as outfile:
            if name in outfile:
                if not overwrite:
                    raise FileExistsError(f"{filename} already has a map {name}: give overwrite=True to replace it")
                del outfile[name]

            options = {} if compression is None else {"compression": compression, "shuffle": True}
            dataset = outfile.create_dataset(name, data=self.values, chunks=True, **options)

            write_lightcone_metadata(dataset, self.metadata or {})  # keep SnapshotLightcone metadata

            dataset.attrs["Units"] = str(self.units or "dimensionless")

            for attr, value in self.geometry.attributes().items():
                dataset.attrs[attr] = value

            dataset.attrs["SPH kernel"] = "none" if self.kernel is None else self.kernel.name
            dataset.attrs["particle types"] = np.array(self.particle_types or ["none"], dtype=object)
            dataset.attrs["added"] = json.dumps(self.added)
            dataset.attrs["Description"] = "Sum of the values of the particles in each pixel (SWIFTLET)"

    @classmethod
    def read(cls, filename, name, simulation=None):
        """
        Returns a map written by write, to add more particles to or to use.

        :param  filename:   the HDF5 file
        :type   filename:   str
        :param  name:       name of the map's dataset
        :type   name:       str
        :param  simulation: the simulation, to read its SPH kernel from if the map has none yet
        :type   simulation: swiftlet.Simulation
        """
        import h5py

        from .snapshot_lightcone import read_lightcone_metadata

        with h5py.File(filename, "r") as infile:
            if name not in infile:
                raise KeyError(f"no map {name} in {filename}: it has {list_maps(filename)}")
            dataset = infile[name]
            attrs = dataset.attrs

            def text(value):
                return value.decode() if isinstance(value, bytes) else str(value)

            kernel = text(attrs["SPH kernel"])
            # a map read may be larger than MAX_GRID_NPIX if it is made of smaller ones.
            # make sure adding more particles to it is refused
            lightcone_map = cls.__new__(cls)
            lightcone_map._check_size = False
            lightcone_map.__init__(
                geometry=geometry_from_attributes(attrs),
                kernel=None if kernel == "none" else kernel,
                simulation=simulation,
                units=text(attrs["Units"]),
            )
            del lightcone_map._check_size
            lightcone_map.values[:] = dataset[...]
            metadata = read_lightcone_metadata(dataset)
            lightcone_map.metadata = metadata or None
            lightcone_map.added = json.loads(text(attrs["added"]))
        return lightcone_map
