#!/bin/env python
"""
Module for handling the pixels of SWIFTLET's lightcone maps and how particles are added to them.

:class:`HealpixGeometry` describes a HEALPix map (all-sky, a range of its pixels, or a partial map) and
:class:`GnomonicGeometry` a grid in the angles from a beam's axis (whole, or a window of a larger grid). Each finds the
particles reaching its pixels (``reaching``) and adds their values smoothed by the projected SPH kernel (``deposit``):
with healpy for HEALPix maps, and on all of SWIFTLET's threads (numba) for gnomonic maps.
:class:`~swiftlet.lightcone_maps.SnapshotLightconeMap` holds a map of either.

Geometries can be defined or imported from either a lightcones metadata or another map.
"""

import os
import copy
import sys
import warnings
import numpy as np
import unyt

try:
    from numba import njit, prange

    _HAVE_NUMBA = True
except ImportError:
    _HAVE_NUMBA = False
    prange = range

__all__ = [
    "HealpixGeometry",
    "GnomonicGeometry",
    "geometry_from_attributes",
    "in_lightcone_beam",
    "lightcone_solid_angle",
    "MapCoverageWarning",
    "MapDistortionWarning",
]

# number of particles whose pixels are found and weighted at once, to limit memory
DEPOSIT_CHUNK_SIZE = 100_000

# values are added to a map with a histogram of the whole map when there are at least this fraction of its number of
# pixels, otherwise only to the pixels touched
BINCOUNT_FRACTION = 0.25

# the smallest part of the sky a lightcone must cover to be mapped with HEALPix (a beam of radius 60 deg)
MIN_HEALPIX_SKY_FRACTION = 0.45

# the most pixels along each side of a beam map filled, larger maps will be made of several smaller ones
MAX_SIDE_NPIX = 16384

# joined maps whose pixels' areas differ by more than this fraction warn with a MapDistortionWarning
MAX_PIXEL_AREA_VARIATION = 0.1

######
# 1) number of bands (or groupings) of columns of a grid for a map per thread
# 2) number of columns of a particle's kernel found by one task, i.e. how many threads can share a particle with a large
# smoothing length
# 3) the max values of a kernel of a batch of particles held kept while the particles are being added to the map.
# 4) the same but for healpix maps
TILES_SPLIT_GLOBALS = (4, 16, 2**24, 2**24)


# warnings for creating an all-sky HEALPix map from a beam lightcone that doesn't cover a significant portion of the sky
class MapCoverageWarning(UserWarning):
    """
    Warning that creating a HEALPix all-sky map from a beam lightcone leaves a signigicant part of the sky empty and
    that the empty pixels are still held in memory when making the map.
    """


class MapDistortionWarning(UserWarning):
    """
    Warning that the pixels of a joined map differ in area by more than MAX_PIXEL_AREA_VARIATION, the map is reaching
    too far from the lattice's axis and the gnomonic projection stretches the pixels.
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


def _warn_distortion(geometry, name=None):
    """
    Warn (MapDistortionWarning) if a joined map's pixels differ in area by more than MAX_PIXEL_AREA_VARIATION.

    :param  geometry:   the joined map's pixels
    :type   geometry:   GnomonicGeometry
    :param  name:       the map's name, for the warning
    :type   name:       str
    """
    smallest, largest = _pixel_area_range(geometry)
    if smallest < (1.0 - MAX_PIXEL_AREA_VARIATION) * largest:
        _warn(
            f"the pixels of the joined map{'' if name is None else ' ' + name} differ in area by "
            f"{1.0 - smallest / largest:.1%} (more than {MAX_PIXEL_AREA_VARIATION:.0%}): it reaches "
            f"{max(geometry.half_width_deg):.3g} deg from the lattice's axis, where the gnomonic projection stretches "
            "the pixels",
            MapDistortionWarning,
        )


def _pixel_area_range(geometry):
    """
    Returns the range of pixel areas [steradian] in a gnomonic map as a tuple(corner pixels, pixels closest to beam axis
    ).

    Note a gnomonic projection's pixels area on the celestial sphere shrink away from the axis.

    :param  geometry:   the grid
    :type   geometry:   GnomonicGeometry
    """
    nx, ny = geometry.shape
    nearest = [int(np.clip(np.round(-f - 0.5), 0, n - 1)) for f, n in zip(geometry.first_pixel, geometry.shape)]
    areas = []
    for i, j in ((0, 0), (0, ny - 1), (nx - 1, 0), (nx - 1, ny - 1), tuple(nearest)):
        pixel = geometry.window((geometry.first_pixel[0] + i, geometry.first_pixel[1] + j), (1, 1))
        areas.append(float(pixel.pixel_area[0, 0]))
    return min(areas), max(areas)


def _unit_vectors(vectors):
    """
    Returns vectors of shape (N, 3) scaled to unit length, (0, 0, 1) for a zero vector (a particle at the observer).

    :param  vectors:    the vectors
    :type   vectors:    numpy.ndarray
    """
    norm = np.sqrt(np.sum(vectors**2, axis=1))[:, None]
    with np.errstate(invalid="ignore"):
        unit = vectors / norm
    return np.where(norm > 0, unit, np.array([0.0, 0.0, 1.0]))


def _text(value):
    """Returns an attribute as text (h5py may read strings as bytes)."""
    return value.decode() if isinstance(value, bytes) else str(value)


def _beam_shape(ang_radius_deg, ang_side_length_deg):
    """
    Returns a beam's radius and side [deg] as floats or None, checked: at most one given, and positive.

    :param  ang_radius_deg:         radius [deg] of a circular beam, or None
    :type   ang_radius_deg:         float
    :param  ang_side_length_deg:    side [deg] of a square beam, or None
    :type   ang_side_length_deg:    float
    """
    if ang_radius_deg is not None and ang_side_length_deg is not None:
        raise TypeError("give ang_radius_deg for a circular beam or ang_side_length_deg for a square one, not both")
    for name, value in (("ang_radius_deg", ang_radius_deg), ("ang_side_length_deg", ang_side_length_deg)):
        if value is not None and not value > 0:
            raise ValueError(f"{name} must be positive, not {value}")
    return tuple(None if value is None else float(value) for value in (ang_radius_deg, ang_side_length_deg))


def _in_beam(vectors, axis, side_axes, ang_radius_deg=None, ang_side_length_deg=None):
    """
    Returns True for the directions inside a circular or square beam.

    :param  vectors:                unit vectors of the directions, shape (N, 3)
    :type   vectors:                numpy.ndarray
    :param  axis:                   unit vector of the beam's axis
    :type   axis:                   numpy.ndarray
    :param  side_axes:              the square beam's side axes (u, v)
    :type   side_axes:              tuple of numpy.ndarray
    :param  ang_radius_deg:         radius [deg] of a circular beam
    :type   ang_radius_deg:         float
    :param  ang_side_length_deg:    side [deg] of a square beam, in place of ang_radius_deg
    :type   ang_side_length_deg:    float
    """
    along = vectors @ axis
    if ang_side_length_deg is not None:
        half = 0.5 * np.deg2rad(float(ang_side_length_deg))
        u, v = side_axes
        x, y = np.arctan2(vectors @ u, along), np.arctan2(vectors @ v, along)
        return (along > 0) & (np.abs(x) <= half) & (np.abs(y) <= half)
    chord = np.linalg.norm(vectors - axis, axis=-1)
    return 2.0 * np.arcsin(np.minimum(0.5 * chord, 1.0)) <= np.deg2rad(float(ang_radius_deg))


def lightcone_solid_angle(metadata):
    """
    Returns the solid angle [steradian] of a lightcone from its metadata, None if the metadata doesn't say.

    Gives 4 pi for an all-sky lightcone, ``2 pi (1 - cos r)`` for a beam of radius r, and ``4 arcsin(sin^2(s / 2))``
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


def in_lightcone_beam(metadata, vectors):
    """
    Returns True for the directions that are inside a lightcone's beam.

    :param  metadata:   the lightcone's metadata
    :type   metadata:   dict
    :param  vectors:    unit vectors of the directions, shape (N, 3)
    :type   vectors:    numpy.ndarray
    """
    from .snapshot_lightcone import SnapshotSquareBeam

    beam_lightcone_types = ("SnapshotBeam", "SnapshotSquareBeam")
    vectors = np.asarray(vectors, dtype=float).reshape(-1, 3)
    if metadata.get("lightcone_type") not in beam_lightcone_types or metadata.get("beam_vector") is None:
        return np.ones(len(vectors), dtype=bool)

    axis = np.asarray(metadata["beam_vector"], dtype=float)
    axis = axis / np.linalg.norm(axis)

    side = metadata.get("ang_side_length_deg")
    side_axes = SnapshotSquareBeam.side_axes_of(axis, metadata.get("square_rotation_deg") or 0.0)

    return _in_beam(vectors, axis, side_axes, metadata.get("ang_radius_deg") if side is None else None, side)


def geometry_from_attributes(attrs, ipix=None):
    """
    Returns the geometry of a map written by SnapshotLightconeMap.write, from its attributes.

    :param  attrs:  the attributes of the map's dataset (or group)
    :type   attrs:  dict
    :param  ipix:   a partial HEALPix map's ipix dataset
    :type   ipix:   h5py.Dataset
    """
    kind = _text(attrs.get("geometry", "HEALPix"))
    if kind == "HEALPix partial":
        if ipix is None:
            raise ValueError("a partial HEALPix map's pixels are given by its ipix dataset")
        pixel_range = attrs.get("pixel_range")
        return HealpixGeometry(
            int(np.ravel(ipix.attrs["nside"])[0]),
            nest=_text(ipix.attrs["order"]) == "NESTED",
            pixel_range=None if pixel_range is None else tuple(int(p) for p in pixel_range),
            ipix=ipix[...],
        )

    if kind == "HEALPix":
        pixel_range = attrs.get("pixel_range")
        return HealpixGeometry(
            int(np.ravel(attrs["nside"])[0]),  # a number or an array as lightcone_io writes it
            nest=_text(attrs["ordering"]) == "NEST",
            pixel_range=None if pixel_range is None else tuple(int(p) for p in pixel_range),
        )

    if kind == "gnomonic":

        def number_or_none(name):
            return None if _text(attrs[name]) == "none" else float(np.ravel(attrs[name])[0])

        pixel_size_deg = float(np.ravel(attrs["pixel_size_deg"])[0])  # same as lightcone_io writes
        grid = GnomonicGeometry(
            attrs["grid_axis"],
            pixel_size_deg,  # one pixel each side, replaced by the window written
            pixel_size_deg,
            side_axes=tuple(attrs["grid_side_axes"]),
            ang_radius_deg=number_or_none("lightcone_ang_radius_deg"),
            ang_side_length_deg=number_or_none("lightcone_ang_side_length_deg"),
        )
        grid._set_window(tuple(attrs["first_pixel"]), tuple(attrs["shape"]))

        beam = np.asarray(attrs["lightcone_beam_vector"], dtype=float)
        grid.beam_axis = beam / np.linalg.norm(beam)
        grid.beam_side_axes = tuple(np.asarray(a, dtype=float) for a in attrs["lightcone_beam_side_axes"])

        return grid

    raise ValueError(f"unknown map geometry {kind!r}")


class HealpixGeometry:
    """
    The pixels of a HEALPix map (all-sky and partial).

    A range of pixels, ``pixel_range = (first, end)``, is how a map is split between the files of a shell. A partial map
    holds only the pixels in ``ipix`` (sorted HEALPix indices) and their values if the pixel is reached by particles.
    """

    def __init__(self, nside, nest=False, pixel_range=None, ipix=None):
        """
        :param  nside:          HEALPix resolution
        :type   nside:          int
        :param  nest:           If True, the nested ordering, otherwise ring ordering
        :type   nest:           bool
        :param  pixel_range:    pixels first to end - 1 of the map, (first, end). If None, use the whole map
        :type   pixel_range:    tuple
        :param  ipix:           HEALPix indices of a partial map's pixels, sorted without repeats, within pixel range if
                                given (an MPI ranks part of the map)
        :type   ipix:           numpy.ndarray
        """
        import healpy as hp

        self._hp = hp
        self.nside = int(nside)
        if not hp.isnsideok(self.nside):
            raise ValueError(f"nside must be a power of 2, not {nside}")
        self.nest = bool(nest)
        self.npix = hp.nside2npix(self.nside)  # the number of pixels of the whole map, as healpy names it
        self.pixel_radius = hp.max_pixrad(self.nside)  # largest angle [radian] from a pixel's centre to its corners
        self.pixel_area = hp.nside2pixarea(self.nside)  # [steradian]

        first, end = (0, self.npix) if pixel_range is None else (int(p) for p in pixel_range)
        if not 0 <= first < end <= self.npix:
            raise ValueError(
                f"pixel_range must be within the {self.npix} pixels of nside {self.nside}, not {pixel_range}"
            )

        self.pixel_range = (first, end)
        self.ipix = None
        if ipix is not None:
            self.ipix = np.asarray(ipix, dtype=np.int64).reshape(-1)
            if np.any(np.diff(self.ipix) <= 0) or (len(self.ipix) and not first <= self.ipix[0] <= self.ipix[-1] < end):
                raise ValueError(
                    f"ipix must be sorted HEALPix indices of nside {self.nside} from {first} to {end - 1}, without "
                    "repeats"
                )
        self.nr_pixels = end - first if self.ipix is None else len(self.ipix)  # of the map, range or partial map
        self.shape = (self.nr_pixels,)

    def __getstate__(self):  # noqa: D105
        return {k: v for k, v in self.__dict__.items() if k != "_hp"}  # healpy is imported again (to send to MPI ranks)

    def __setstate__(self, state):  # noqa: D105
        import healpy as hp

        self.__dict__.update(state)
        self._hp = hp

    @property
    def is_partial(self):
        """True for a partial map."""
        return self.ipix is not None

    def __repr__(self):  # noqa: D105
        text = f"HEALPix nside {self.nside} ({'nest' if self.nest else 'ring'})"

        whole = self.pixel_range == (0, self.npix)
        text += "" if whole else f" pixels {self.pixel_range[0]} to {self.pixel_range[1] - 1}"
        return text + (f" partial, {self.nr_pixels} pixels" if self.is_partial else "")

    def __eq__(self, other):  # noqa: D105
        if not isinstance(other, HealpixGeometry) or (other.nside, other.nest, other.pixel_range) != (
            self.nside,
            self.nest,
            self.pixel_range,
        ):
            return False
        if self.is_partial or other.is_partial:
            return self.is_partial and other.is_partial and np.array_equal(self.ipix, other.ipix)
        return True

    def same_lattice(self, other):
        """
        Returns True if the other geometry has the same nside and ordering.

        :param  other:  the other map's geometry
        :type   other:  HealpixGeometry
        """
        return isinstance(other, HealpixGeometry) and (other.nside, other.nest) == (self.nside, self.nest)

    def offset_in(self, other):
        """
        Returns the index of this range's first pixel in another range (or whole map) containing it.

        The position is returned as the index of its first pixel in the larger map (or region),
        so ``other_values[i:i + nr_pixels]`` are its pixels.

        :param  other:  the range or map containing this one
        :type   other:  HealpixGeometry
        """
        if not self.same_lattice(other):
            raise ValueError(f"{self!r} is not of the same pixels as {other!r}")
        if self.is_partial or other.is_partial:
            raise ValueError("a partial HEALPix map's pixels are placed by their ipix, not by an offset")
        if not other.pixel_range[0] <= self.pixel_range[0] < self.pixel_range[1] <= other.pixel_range[1]:
            raise ValueError(f"{self!r} is not inside {other!r}")
        return self.pixel_range[0] - other.pixel_range[0]

    def reaching(self, coordinates, search_radius):
        """
        Returns True for the particles that may add to these pixels.

        With ring ordering only particles whose search radius (plus a pixel) reaches the sub-regions's band of
        colatitudes can be added to the map.
        Whilst for nest ordered maps, particles are tested against ranges of pixels.

        The deposit methods find which pixels each adds to.

        :param  coordinates:    positions of the particles relative to the observer
        :type   coordinates:    unyt.array.unyt_array or numpy.ndarray
        :param  search_radius:  angle [radian] within which each particle adds to pixels (0 for its own pixel only)
        :type   search_radius:  numpy.ndarray
        """
        if self.nest or self.pixel_range == (0, self.npix):
            return np.ones(len(coordinates), dtype=bool)

        # the colatitudes of the range's first and last rings
        low, high = sorted(self._hp.pix2ang(self.nside, np.array(self.pixel_range) - [0, 1], nest=False)[0])

        theta = np.arccos(np.clip(self.unit_vectors(coordinates)[:, 2], -1.0, 1.0))
        reach = np.asarray(search_radius, dtype=float) + self.pixel_radius

        return (theta + reach >= low) & (theta - reach <= high)

    __hash__ = None

    def attributes(self):
        """
        Returns the map's geometry as attributes to write with the map.

        A partial map's nside and ordering are written on its ipix dataset instead (see ipix_attributes), so that
        lightcone_io doesn't take it for an all-sky map.
        """
        if self.is_partial:
            whole = self.pixel_range == (0, self.npix)
            return {"geometry": "HEALPix partial", **({} if whole else {"pixel_range": np.array(self.pixel_range)})}
        return {
            "geometry": "HEALPix",
            "nside": self.nside,
            "ordering": "NEST" if self.nest else "RING",
            "pixel_range": np.array(self.pixel_range),
        }

    def ipix_attributes(self):
        """Returns the attributes of a partial map's ipix dataset: nside and order ("RING" or "NESTED")."""
        return {"nside": self.nside, "order": "NESTED" if self.nest else "RING"}

    def check_fillable(self):
        """Do nothing: any HEALPix map can be filled with particles."""

    def check_lightcone(self, metadata):
        """
        Accept particles of any lightcone (see warn_coverage).

        :param  metadata:   the lightcone's metadata
        :type   metadata:   dict
        """

    def warn_coverage(self, metadata, stacklevel=5):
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
        if self.is_partial or lightcone_type is None or lightcone_type == "SnapshotAllSky":
            return
        solid_angle = lightcone_solid_angle(metadata)
        if solid_angle is None or solid_angle < (1.0 - 1e-9) * MIN_HEALPIX_SKY_FRACTION * 4.0 * np.pi:
            covers = "an unknown part" if solid_angle is None else f"{solid_angle / (4.0 * np.pi):.1%}"
            warning_str = (
                f"HEALPix maps are all-sky and your {lightcone_type} lightcone covers {covers} of the sky, "
                f"meaning a majority of the map will be empty but is still held in memory. A partial HEALPix map "
                "(make_all_sky=False) holds only the pixels the particles reach, and a map on a gnomonic map "
                "a gnomonic map (GnomonicGeometry, make_beam_map) only the beam",
            )
            _warn(warning_str, MapCoverageWarning)

    def deposit(self, map_values, coordinates, values, angular_hsml=None, projected=None, chunk_size=None, totals=None):
        """
        Add (in place) particle values to the map.

        Particles whose search radius (``projected.gamma`` times their angular smoothing length) is smaller than a pixel
        add to the pixel whose centre is closest, the same as particles without smoothing. The other particles are
        spread over the pixels whose centres are within their search radius. The value added to each pixel in the search
        radius is weighted by the shape of the SPH kernel.


        :param  map_values:     the map's values, shape (nr_pixels,), or a partial map's PixelSums, updated in place
        :type   map_values:     numpy.ndarray
        :param  coordinates:    positions of the particles relative to the observer, shape (N, 3)
        :type   coordinates:    unyt.array.unyt_array or numpy.ndarray
        :param  values:         particle values to add to the map, shape (N,)
        :type   values:         numpy.ndarray
        :param  angular_hsml:   particle angular smoothing lengths [radian], shape (N,). If None, no smoothing
        :type   angular_hsml:   numpy.ndarray
        :param  projected:      the projected kernel, needed with angular_hsml
        :type   projected:      swiftlet.sph_kernels.ProjectedKernel
        :param  chunk_size:     number of smoothed particles weighted at once. If None, DEPOSIT_CHUNK_SIZE
        :type   chunk_size:     int
        :param  totals:         sum of each particle's kernel over all its pixels, negative if not known yet
        :type   totals:         numpy.ndarray
        """
        if self.is_partial != isinstance(map_values, PixelSums):
            raise TypeError("a partial HEALPix map is filled through a PixelSums of its pixels and values (only)")
        vectors = self.unit_vectors(coordinates)
        values = np.asarray(values, dtype=float)
        first, end = self.pixel_range
        if angular_hsml is None:
            single = np.ones(len(values), dtype=bool)
        else:
            if projected is None:
                raise TypeError("the HEALPix map needs the projected kernel to smooth the particles")
            angular_hsml = np.asarray(angular_hsml, dtype=float)
            single = projected.gamma * angular_hsml < self.pixel_radius

        # particles smaller than a pixel: all of their value in their own pixel
        if np.any(single):
            pixels = self._hp.vec2pix(self.nside, *vectors[single].T, nest=self.nest)
            inside = (pixels >= first) & (pixels < end)
            _add_to_map(map_values, pixels[inside] - first, values[single][inside])

        # the others: spread over the pixels within their search radius, in chunks of at most chunk_size particles and
        # about TILES_SPLIT_GLOBALS[3] pixels (a few large particles, near the observer or at a high nside, have many
        # pixels each)
        smoothed = np.flatnonzero(~single)
        chunk_size = DEPOSIT_CHUNK_SIZE if chunk_size is None else int(chunk_size)
        radius = projected.gamma * angular_hsml[smoothed] if len(smoothed) else np.zeros(0)
        total_pairs = np.cumsum(np.pi * (radius / np.sqrt(self.pixel_area) + 1.0) ** 2)
        start = 0
        while start < len(smoothed):
            before = total_pairs[start - 1] if start else 0.0
            stop = int(np.searchsorted(total_pairs, before + TILES_SPLIT_GLOBALS[3], side="right"))
            stop = min(max(stop, start + 1), start + chunk_size)
            _deposit_smoothed(map_values, self, vectors, values, angular_hsml, projected, smoothed[start:stop], totals)
            start = stop

    def unit_vectors(self, coords):
        """
        Returns the directions of particle positions relative to the observer as unit vectors.

        :param  coords:    positions relative to the observer, shape (N, 3)
        :type   coords:    unyt.array.unyt_array or numpy.ndarray
        """
        if hasattr(coords, "units"):
            coords = np.asarray(coords.to_value("Mpc"), dtype=float)
        return _unit_vectors(coords)


class GnomonicGeometry:
    """
    The pixels of a gnomonic map of a beam: a regular grid in the angles x and y from the beam's axis.

    A direction c has the angles ``x = arctan(c.u / c.b)`` and ``y = arctan(c.v / c.b)``, with b the beam's axis and u,
    v its transverse axes, so a square beam of side s is exactly ``|x|, |y| <= s / 2``. The pixels are squares in x
    and y.

    The grid is a window of a lattice of pixels: ``first_pixel`` is the lattice index of its first pixel along x and y,
    and ``shape`` its number of pixels. The constructor makes a grid centred on the axis, and ``window`` other windows
    whose pixels line up with it. The kernel is evaluated at the true angles and the pixel areas are exact.
    """

    def __init__(
        self, beam_vector, half_width_deg, pixel_size_deg, side_axes=None, ang_radius_deg=None, ang_side_length_deg=None
    ):
        """
        :param  beam_vector:            the beam's axis, the direction of the line of sight
        :type   beam_vector:            numpy.ndarray, tuple or list
        :param  half_width_deg:         half the width [deg] of the map along u and v (transverse axes), one value for
                                        both or two
        :type   half_width_deg:         float or sequence of float
        :param  pixel_size_deg:         width [deg] of the pixels along u and v
        :type   pixel_size_deg:         float
        :param  side_axes:              the transverse axes (u, v) to the direction of the beam, perpendicular to each
                                        other. If None, the transervse axes of SnapshotSquareBeam or SnapshotBeam are
                                        used.
        :type   side_axes:              tuple
        :param  ang_radius_deg:         radius [deg] of a circular beam, for in_beam (not with ang_side_length_deg)
        :type   ang_radius_deg:         float
        :param  ang_side_length_deg:    side [deg] of a square beam along u and v, for in_beam (not with ang_radius_deg)
        :type   ang_side_length_deg:    float
        """
        from .snapshot_lightcone import SnapshotSquareBeam

        beam = np.asarray(beam_vector, dtype=float).reshape(3)

        if not np.linalg.norm(beam) > 0:
            raise ValueError(f"beam_vector must be a non-zero vector, not {beam_vector}")

        self.grid_axis = beam / np.linalg.norm(beam)

        # if no side axes give then assume the same axes as the beam lightcone
        if side_axes is None:
            side_axes = SnapshotSquareBeam.side_axes_of(self.grid_axis, 0.0)

        u, v = (np.asarray(axis, dtype=float).reshape(3) for axis in side_axes)
        u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
        # check transverse axes are actually perpendicular
        if max(abs(u @ self.grid_axis), abs(v @ self.grid_axis), abs(u @ v)) > 1e-6:
            raise ValueError("side_axes must be perpendicular to the beam_vector and to each other")

        self.grid_side_axes = (u, v)

        half = np.broadcast_to(np.asarray(half_width_deg, dtype=float), (2,))
        if not (np.all(half > 0) and np.all(half < 90.0) and pixel_size_deg > 0):
            raise ValueError(
                f"half_width_deg must be between 0 and 90 and pixel_size_deg positive, not {half_width_deg}, "
                f"{pixel_size_deg}"
            )

        self.pixel_size_deg = float(pixel_size_deg)
        self.pixel_size = np.deg2rad(self.pixel_size_deg)  # [radian]

        self.pixel_radius = self.pixel_size / np.sqrt(2.0)  # from a pixel's centre to its corners, near the axis

        # centred on the axis
        shape = tuple(int(np.ceil(2.0 * np.deg2rad(h) / self.pixel_size - 1e-9)) for h in half)
        self._set_window((-0.5 * shape[0], -0.5 * shape[1]), shape)

        # the beam's shape, for in_beam: a circle, a square, or not given (the whole grid)
        self.ang_radius_deg, self.ang_side_length_deg = _beam_shape(ang_radius_deg, ang_side_length_deg)

        # the use the vector and axes of beam of the lightcone filling the map as the grids beam axis and side axes
        self.beam_axis = self.grid_axis
        self.beam_side_axes = self.grid_side_axes

    def _set_window(self, first_pixel, shape):
        """
        Set the window of the lattice the grid covers with the first pixel along each axis and the number of pixels.

        :param  first_pixel:    lattice index of the first pixel along x and y (whole, or whole and a half)
        :type   first_pixel:    tuple of float
        :param  shape:          number of pixels along x and y
        :type   shape:          tuple
        """
        first_pixel = tuple(float(f) for f in first_pixel)
        shape = tuple(int(n) for n in shape)  # make sure its a reaadable tuple

        if any(2.0 * f != np.round(2.0 * f) for f in first_pixel) or min(shape) < 1:
            raise ValueError(
                f"a window starts at whole (or whole and a half) pixels and has at least one pixel along each side, "
                f"not first_pixel {first_pixel} and shape {shape}"
            )

        self.first_pixel = first_pixel
        self.shape = shape
        self.nr_pixels = shape[0] * shape[1]

        # edges of the pixels [radian]
        self.x_edges = (first_pixel[0] + np.arange(shape[0] + 1)) * self.pixel_size
        self.y_edges = (first_pixel[1] + np.arange(shape[1] + 1)) * self.pixel_size
        if max(abs(self.x_edges).max(), abs(self.y_edges).max()) >= 0.5 * np.pi:
            raise ValueError("the map must be within 90 deg of the grid's axis")

    @property
    def half_width_deg(self):
        """The largest angles [deg] of the grid from it's axis along x and y."""
        return tuple(max(abs(f), abs(f + n)) * self.pixel_size_deg for f, n in zip(self.first_pixel, self.shape))

    def window(self, first_pixel, shape):
        """
        Returns another window of the grid's lattice (same projection, pixels and beam shape), e.g. a region of the grid
        or a larger grid around it.

        :param  first_pixel:    lattice index of the window's first pixel along x and y
        :type   first_pixel:    tuple of float
        :param  shape:          number of pixels along x and y
        :type   shape:          tuple
        """
        window = copy.copy(self)
        window._set_window(first_pixel, shape)
        if not self.same_lattice(window):
            raise ValueError(
                f"a window of this grid starts a whole number of pixels from its first pixel {self.first_pixel}, not "
                f"at {window.first_pixel}"
            )
        return window

    def same_lattice(self, other):
        """
        Returns True if the other grid is a window of the same lattice (same axes and pixels, lined up).

        :param  other:  the other grid
        :type   other:  GnomonicGeometry
        """
        return (
            isinstance(other, GnomonicGeometry)
            and np.isclose(other.pixel_size_deg, self.pixel_size_deg, rtol=1e-12)
            and np.allclose(other.grid_axis, self.grid_axis, atol=1e-12)
            and all(np.allclose(a, b, atol=1e-12) for a, b in zip(other.grid_side_axes, self.grid_side_axes))
            and all(float(a - b).is_integer() for a, b in zip(other.first_pixel, self.first_pixel))
        )

    def offset_in(self, other):
        """
        Returns the index (i, j) of this grid's first pixel in another grid of the same lattice containing it.

        The index of its first pixel in the other grid along x and y, so ``other_values[i:i + nx, j:j + ny]`` are its
        pixels.

        :param  other:  the grid containing this one
        :type   other:  GnomonicGeometry
        """
        if not self.same_lattice(other):
            raise ValueError(f"{self!r} is not a window of the same lattice as {other!r}")

        offset = tuple(int(a - b) for a, b in zip(self.first_pixel, other.first_pixel))

        if min(offset) < 0 or any(o + n > m for o, n, m in zip(offset, self.shape, other.shape)):
            raise ValueError(f"{self!r} is not inside {other!r}")

        return offset

    def regions(self, max_npix=None, nr_regions=None):
        """
        Returns windows of the lattice covering the grid once, in order along x then y.

        :param  max_npix:   the most pixels along each side of a region. If None (and no nr_regions), MAX_SIDE_NPIX
        :type   max_npix:   int
        :param  nr_regions: number of regions along x and y, in place of max_npix
        :type   nr_regions: tuple
        """
        if max_npix is not None and nr_regions is not None:
            raise TypeError("give max_npix or nr_regions, not both")

        if nr_regions is None:
            max_npix = MAX_SIDE_NPIX if max_npix is None else int(max_npix)

            if max_npix < 1:
                raise ValueError(f"max_npix must be at least 1, not {max_npix}")

            nr_regions = tuple(-(-n // max_npix) for n in self.shape)
        nr_regions = tuple(int(t) for t in nr_regions)

        if any(not 1 <= t <= n for t, n in zip(nr_regions, self.shape)):
            raise ValueError(f"nr_regions must be between 1 and the grid's shape {self.shape}, not {nr_regions}")

        edges = [np.linspace(0, n, t + 1).astype(int) for n, t in zip(self.shape, nr_regions)]

        return [
            self.window(
                (self.first_pixel[0] + edges[0][a], self.first_pixel[1] + edges[1][b]),
                (edges[0][a + 1] - edges[0][a], edges[1][b + 1] - edges[1][b]),
            )
            for a in range(nr_regions[0])
            for b in range(nr_regions[1])
        ]

    def with_beam(self, beam_vector, ang_radius_deg=None, ang_side_length_deg=None, square_rotation_deg=0.0):
        """
        Returns the grid, filled from the particles of another beam.

        The grid then accepts that beam's particles (check_lightcone), and its in_beam is that beam's shape.

        :param  beam_vector:            the beam's axis
        :type   beam_vector:            numpy.ndarray, shape (3,)
        :param  ang_radius_deg:         radius [deg] of a circular beam
        :type   ang_radius_deg:         float
        :param  ang_side_length_deg:    side [deg] of a square beam
        :type   ang_side_length_deg:    float
        :param  square_rotation_deg:    angle [deg] the square beam is turned about its axis (see SnapshotSquareBeam)
        :type   square_rotation_deg:    float
        """
        from .snapshot_lightcone import SnapshotSquareBeam

        shape = _beam_shape(ang_radius_deg, ang_side_length_deg)
        beam = np.asarray(beam_vector, dtype=float).reshape(3)
        beam = beam / np.linalg.norm(beam)

        grid = copy.copy(self)
        grid.beam_axis = beam
        grid.beam_side_axes = SnapshotSquareBeam.side_axes_of(beam, square_rotation_deg)

        grid.ang_radius_deg, grid.ang_side_length_deg = shape
        return grid

    @property
    def is_offset_beam(self):
        """True if the grid is filled from a beam other than its lattice's axis (see with_beam)."""
        return not (
            np.allclose(self.beam_axis, self.grid_axis, atol=1e-12)
            and all(np.allclose(a, b, atol=1e-12) for a, b in zip(self.beam_side_axes, self.grid_side_axes))
        )

    @classmethod
    def from_metadata(cls, metadata, pixel_size_deg, padding_deg=0.0):
        """
        Returns a grid just covering a beam lightcone's beam, plus padding_deg on each side.

        The grid covers the beam's cross-section (a square beam's square, or the square around a circular beam) plus
        the extra area given by padding_deg on each side.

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
            raise ValueError(
                f"a grid from a lightcone's metadata needs a beam lightcone's, not {metadata.get('lightcone_type')}'s: "
                "give the axis and width of a grid of part of an all-sky lightcone, GnomonicGeometry(axis, ...)"
            )

        side = metadata.get("ang_side_length_deg")
        rotation = metadata.get("square_rotation_deg") or 0.0
        half = 0.5 * float(side) if side is not None else float(metadata["ang_radius_deg"])
        axes = SnapshotSquareBeam.side_axes_of(metadata["beam_vector"], rotation)
        shape = {"ang_side_length_deg": float(side)} if side is not None else {"ang_radius_deg": half}

        return cls(metadata["beam_vector"], half + padding_deg, pixel_size_deg, side_axes=axes, **shape)

    def __repr__(self):  # noqa: D105
        centred = self.first_pixel == (-0.5 * self.shape[0], -0.5 * self.shape[1])
        return (
            f"gnomonic map {self.shape[0]} x {self.shape[1]} of {self.pixel_size_deg:g} deg pixels along "
            f"{tuple(round(float(x), 4) for x in self.grid_axis)}"
            + ("" if centred else f" from pixel {tuple(self.first_pixel)}")
            + (
                f", filled from a beam along {tuple(round(float(x), 4) for x in self.beam_axis)}"
                if self.is_offset_beam
                else ""
            )
            + (f", beam radius {self.ang_radius_deg:g} deg" if self.ang_radius_deg is not None else "")
            + (f", beam side {self.ang_side_length_deg:g} deg" if self.ang_side_length_deg is not None else "")
        )

    def __eq__(self, other):  # noqa: D105
        # checks to make sure geometry & beam is the same for different lightcones
        return (
            self.same_lattice(other)
            and other.shape == self.shape
            and other.first_pixel == self.first_pixel
            and (other.ang_radius_deg, other.ang_side_length_deg) == (self.ang_radius_deg, self.ang_side_length_deg)
            and np.allclose(other.beam_axis, self.beam_axis, atol=1e-12)
            and all(np.allclose(a, b, atol=1e-12) for a, b in zip(other.beam_side_axes, self.beam_side_axes))
        )

    __hash__ = None

    @property
    def pixel_area(self):
        """The exact solid angle [steradian] of each pixel, shape (nx, ny)."""
        a, b = np.tan(self.x_edges)[:, None], np.tan(self.y_edges)[None, :]
        corner = np.arctan(a * b / np.sqrt(1.0 + a**2 + b**2))
        return corner[1:, 1:] - corner[:-1, 1:] - corner[1:, :-1] + corner[:-1, :-1]

    @property
    def side_npix(self):
        """The number of pixels along the grid's longer side (see MAX_SIDE_NPIX)."""
        return max(self.shape)

    def check_fillable(self):
        """
        Refuse a grid with more than MAX_SIDE_NPIX per side length.

        Maps with more pixels per side than MAX_SIDE_NPIX should be made of several smaller maps instead.
        """
        if self.side_npix > MAX_SIDE_NPIX:
            width = self.side_npix * self.pixel_size_deg
            raise ValueError(
                f"a grid of {self.shape[0]} x {self.shape[1]} pixels is too large to fill with particles. Use less than"
                f"{MAX_SIDE_NPIX} pixels along a side. Use pixels of at least {width / MAX_SIDE_NPIX:.3g} deg for this "
                f"{width:g} deg grid, or fill its regions (regions) one at a time"
            )

    @property
    def in_beam(self):
        """

        True for the pixels whose centres are inside the beam, shape (nx, ny), all of them if the beam's shape isn't
        known.

        The pixel must fall within the radius of a circular beam or within the square footprint of a square beam.
        If the beams shape is not defined then True for all pixels in the grid.
        Pixels outside a beam get only the parts of kernels of particles near the beams edge asthe lightcone has no
        particles beyond it.
        """
        xc, yc = np.meshgrid(self.x_centres, self.y_centres, indexing="ij")

        if self.is_offset_beam and (self.ang_side_length_deg is not None or self.ang_radius_deg is not None):
            # the pixel centres' directions, in the frame of the beam the map is filled from
            u, v = self.grid_side_axes
            centres = np.tan(xc)[..., None] * u + np.tan(yc)[..., None] * v + self.grid_axis
            centres /= np.linalg.norm(centres, axis=-1)[..., None]
            along = centres @ self.beam_axis
            return _in_beam(centres, self.beam_axis, self.beam_side_axes, self.ang_radius_deg, self.ang_side_length_deg)

        # square beam
        if self.ang_side_length_deg is not None:
            half = 0.5 * np.deg2rad(self.ang_side_length_deg)
            return (np.abs(xc) <= half) & (np.abs(yc) <= half)

        # circular beam
        if self.ang_radius_deg is not None:
            # the angle of a pixel centre (tan x, tan y, 1) from the axis
            return np.arctan(np.hypot(np.tan(xc), np.tan(yc))) <= np.deg2rad(self.ang_radius_deg)

        return np.ones(self.shape, dtype=bool)

    @property
    def x_centres(self):
        """Angles x [radian] of the centres of the columns."""
        return 0.5 * (self.x_edges[1:] + self.x_edges[:-1])

    @property
    def y_centres(self):
        """Angles y [radian] of the centres of the rows."""
        return 0.5 * (self.y_edges[1:] + self.y_edges[:-1])

    def frame(self, coordinates):
        """
        Returns the unit vectors of positions in the beam's frame (u, v, b), shape (N, 3).

        :param  coordinates:    positions relative to the observer, shape (N, 3)
        :type   coordinates:    unyt.array.unyt_array or numpy.ndarray
        """
        if hasattr(coordinates, "units"):
            coordinates = np.asarray(coordinates.to_value(unyt.Mpc))
        rotation = np.column_stack([self.grid_side_axes[0], self.grid_side_axes[1], self.grid_axis])
        return _unit_vectors(coordinates @ rotation)  # a particle at the observer: along the axis

    def reaching(self, coordinates, search_radius):
        """
        Returns True for the particles whose search radius reaches pixels in the grid.

        :param  coordinates:    positions of the particles relative to the observer.
        :type   coordinates:    unyt.array.unyt_array or numpy.ndarray
        :param  search_radius:  angle [radian] within which each particle adds to pixels, shape (N,)
        :type   search_radius:  numpy.ndarray
        """
        search_radius = np.asarray(search_radius, dtype=float)

        spans = np.where(search_radius < self.pixel_radius, 0.0, np.floor(1.2 * search_radius / self.pixel_size) + 2.0)
        x0, y0 = self.x_edges[0], self.y_edges[0]

        return _grid_reach(
            self.frame(coordinates), search_radius, x0, y0, self.pixel_size, self.pixel_radius, self.shape
        )[0]

    def angles_of(self, coordinates):
        """
        Returns the angles x and y [radian] of positions relative to the observer.

        :param  coordinates:    positions relative to the observer, shape (N, 3)
        :type   coordinates:    unyt.array.unyt_array or numpy.ndarray
        """
        frame = self.frame(coordinates)
        return np.arctan2(frame[:, 0], frame[:, 2]), np.arctan2(frame[:, 1], frame[:, 2])

    def attributes(self):
        """Returns the map's geometry as attributes."""
        return {
            "geometry": "gnomonic",
            # the lattice's axis and side axes (not beam_vector: that is the lightcone's, in its metadata)
            "grid_axis": self.grid_axis,
            "grid_side_axes": np.array(self.grid_side_axes),
            "first_pixel": np.array(self.first_pixel),
            "shape": np.array(self.shape),
            "pixel_size_deg": self.pixel_size_deg,
            "lightcone_beam_vector": self.beam_axis,  # the beam the map is filled from (see with_beam)
            "lightcone_beam_side_axes": np.array(self.beam_side_axes),
            "lightcone_ang_radius_deg": "none" if self.ang_radius_deg is None else self.ang_radius_deg,
            "lightcone_ang_side_length_deg": "none" if self.ang_side_length_deg is None else self.ang_side_length_deg,
        }

    def check_lightcone(self, metadata):
        """
        Refuse particles of a beam lightcone other than the beam the grid is filled from (all-sky lightcones are
        accepted).

        :param  metadata:   the lightcone's metadata
        :type   metadata:   dict
        """
        beam_lightcone_types = ("SnapshotBeam", "SnapshotSquareBeam")
        lightcone_type = metadata.get("lightcone_type")
        if lightcone_type is not None and lightcone_type not in beam_lightcone_types + ("SnapshotAllSky",):
            raise ValueError(f"a gnomonic map is made of an all-sky or beam lightcone, not of a {lightcone_type}")
        beam = metadata.get("beam_vector")
        if beam is not None:
            beam = np.asarray(beam, dtype=float) / np.linalg.norm(beam)
            if not np.allclose(beam, self.beam_axis, atol=1e-9):
                raise ValueError(f"the particles are of a beam along {beam.tolist()}, not the map's {self!r}")

    def deposit(self, map_values, coordinates, values, angular_hsml=None, projected=None, chunk_size=None, totals=None):
        """
        Add (in place) the values of particles, smoothed with the projected SPH kernel, to the map.

        Particles whose search radius is smaller than a pixel add all of their value to the pixel whose centre is
        closest, the same as particles without smoothing. The other particles are spread over the pixels within their
        search radius, with the value added to to the pixels weighted by their SPH kernel shape.
        Particles outside the map add to pixels within the map if the pixel is within their search radius.

        :param  map_values:     the map, shape (nx, ny), updated in place
        :type   map_values:     numpy.ndarray
        :param  coordinates:    positions of the particles relative to the observer
        :type   coordinates:    unyt.array.unyt_array or numpy.ndarray
        :param  values:         value each particle can add, shape (N,)
        :type   values:         numpy.ndarray
        :param  angular_hsml:   angular smoothing lengths [radian], shape (N,). If None, no smoothing
        :type   angular_hsml:   numpy.ndarray
        :param  projected:      the projected kernel, needed with angular_hsml
        :type   projected:      swiftlet.sph_kernels.ProjectedKernel
        :param  chunk_size:     not used, for the same call as HealpixGeometry.deposit
        :type   chunk_size:     int
        :param  totals:         sum of each particle's kernel over all its pixels (negative if unknown), shape (N,),
                                updated in place
        :type   totals:         numpy.ndarray
        """
        self.check_fillable()  # check grid is correct size

        # prep all datasets
        frame = np.ascontiguousarray(self.frame(coordinates))
        values = np.ascontiguousarray(values, dtype=float)
        if angular_hsml is None:
            search_radius = np.zeros(len(values))
            angular_hsml = np.ones(len(values))
            table, table_step = np.zeros(2), 1.0

        else:
            if projected is None:
                raise TypeError("the gnomonic map needs the projected kernel to smooth the particles")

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
            totals,
        )


def _kernel_sum(
    map_values, buffer, offset, keep, pu, pv, pb, hsml_p, max_chord, i0, j0, span, col_tan, col_ok, col_first, row_tan,
    row_ok, row_first, table, table_step, col_lo, col_hi, row_lo, row_hi, scale,
):  # fmt: skip
    """
    Returns the sum of a particle's kernel at the centres of its pixels in columns col_lo to col_hi - 1 and rows row_lo
    to row_hi - 1 (on and outside the map), and adds scale times the kernel to those on the map if scale isn't zero.

    :param  map_values: the map, shape (nx, ny), updated in place if scale isn't zero
    :type   map_values: numpy.ndarray
    :param  buffer:     where the kernel is kept if keep: its values at the pixels around the particle's (a 2 span + 1
                        square, from column i0 - span and row j0 - span, a row of the square after another), from
                        offset, set at the columns and rows found (zero outside the kernel)
    :type   buffer:     numpy.ndarray
    :param  offset:     where the particle's square starts in buffer
    :type   offset:     int
    :param  keep:       If True, keep the kernel in buffer, otherwise only its sum
    :type   keep:       bool
    :param  pu:         the particle's direction in the beam's frame, a unit vector: along u
    :type   pu:         float
    :param  pv:         along v
    :type   pv:         float
    :param  pb:         along the beam's axis
    :type   pb:         float
    :param  hsml_p:     the particle's angular smoothing length [radian]
    :type   hsml_p:     float
    :param  max_chord:  chord of the particle's search radius
    :type   max_chord:  float
    :param  i0:         column of the particle's pixel
    :type   i0:         int
    :param  j0:         row of the particle's pixel
    :type   j0:         int
    :param  span:       number of pixels searched each side of the particle's pixel
    :type   span:       int
    :param  col_tan:    tan of the angle x of the centre of each column, from column col_first (see _deposit_grid)
    :type   col_tan:    numpy.ndarray
    :param  col_ok:     True for the columns within 90 deg of the axis (the others have no pixels)
    :type   col_ok:     numpy.ndarray
    :param  col_first:  the column of col_tan[0]
    :type   col_first:  int
    :param  row_tan:    tan of the angle y of the centre of each row, from row row_first
    :type   row_tan:    numpy.ndarray
    :param  row_ok:     True for the rows within 90 deg of the axis
    :type   row_ok:     numpy.ndarray
    :param  row_first:  the row of row_tan[0]
    :type   row_first:  int
    :param  table:      the projected kernel's table (ProjectedKernel.interp.y), linearly interpolated
    :type   table:      numpy.ndarray
    :param  table_step: the step of the table
    :type   table_step: float
    :param  col_lo:     first column
    :type   col_lo:     int
    :param  col_hi:     column after the last
    :type   col_hi:     int
    :param  row_lo:     first row
    :type   row_lo:     int
    :param  row_hi:     row after the last
    :type   row_hi:     int
    :param  scale:      factor of the kernel added to the map, or zero to add nothing
    :type   scale:      float
    """
    nx, ny = map_values.shape

    width = 2 * span + 1
    row0 = j0 - span - row_first  # the particle's first row in row_tan

    total = 0.0
    d_lo, d_hi = max(0, row_lo - j0 + span), min(width, row_hi - j0 + span)
    for i in range(col_lo, col_hi):
        x_ok = col_ok[i - col_first]
        a = col_tan[i - col_first]
        on_map = scale != 0.0 and 0 <= i < nx

        for d in range(d_lo, d_hi):
            # every weight visited is set,
            # weights are zero outside the kernel so the buffer of weights doesn't need to be cleared
            w = 0.0

            if x_ok and row_ok[row0 + d]:
                b = row_tan[row0 + d]
                inv = 1.0 / np.sqrt(1.0 + a * a + b * b)
                du, dv, db = a * inv - pu, b * inv - pv, inv - pb
                chord = np.sqrt(du * du + dv * dv + db * db)
                if chord < max_chord:
                    # the projected kernel at u from linear interp of its table given by ProjectedKernel
                    u = 2.0 * np.arcsin(0.5 * chord) / hsml_p / table_step
                    iu = int(u)
                    if iu < len(table) - 1:
                        w = table[iu] + (u - iu) * (table[iu + 1] - table[iu])

            if w > 0.0:
                total += w
                j = j0 - span + d
                if on_map and 0 <= j < ny:
                    map_values[i, j] += scale * w

            if keep:
                buffer[offset + (i - i0 + span) * width + d] = w

    return total


def _batch_weights(
    map_values, buffer, batch, offsets, keep, partial, frame, search_radius, angular_hsml, pixel_i, pixel_j, spans,
    col_tan, col_ok, col_first, row_tan, row_ok, row_first, table, table_step, task_particle, task_lo, task_hi, row_lo,
    row_hi,
):  # fmt: skip
    """
    Find the kernels of a batch of particles, a task (some columns of one particle) on each thread.

    Each task finds the particle's kernel at the pixels of its columns, keeping them in the particle's part of buffer
    if kept, and their sum in partial.

    :param  map_values:     the map, not written to (for _kernel_sum's map argument)
    :type   map_values:     numpy.ndarray
    :param  buffer:         the batch's weights, one particle after another (set where they are found)
    :type   buffer:         numpy.ndarray
    :param  batch:          the particles of the batch
    :type   batch:          numpy.ndarray
    :param  offsets:        start of each of the batch's particles' weights in buffer
    :type   offsets:        numpy.ndarray
    :param  keep:           whether each of the batch's particles' weights are kept in buffer
    :type   keep:           numpy.ndarray
    :param  partial:        sum of the kernel over each task's pixels, set in place
    :type   partial:        numpy.ndarray
    :param  frame:          directions of the particles in the beam's frame, see GnomonicGeometry.frame
    :type   frame:          numpy.ndarray
    :param  search_radius:  angular radius [radian] within which each particle updates pixels (gamma times
                            its angular smoothing length)
    :type   search_radius:  numpy.ndarray
    :param  angular_hsml:   angular smoothing length [radian] of each particle
    :type   angular_hsml:   numpy.ndarray
    :param  pixel_i:        column of each particle's pixel
    :type   pixel_i:        numpy.ndarray
    :param  pixel_j:        row of each particle's pixel
    :type   pixel_j:        numpy.ndarray
    :param  spans:          number of pixels searched each side of each particle's pixel
    :type   spans:          numpy.ndarray
    :param  col_tan:        tan of the angle x of each column's centre, from column col_first (see _deposit_grid)
    :type   col_tan:        numpy.ndarray
    :param  col_ok:         True for the columns within 90 deg of the axis (the others have no pixels)
    :type   col_ok:         numpy.ndarray
    :param  col_first:      the column of col_tan[0]
    :type   col_first:      int
    :param  row_tan:        tan of the angle y of each row's centre, from row row_first
    :type   row_tan:        numpy.ndarray
    :param  row_ok:         True for the rows within 90 deg of the axis
    :type   row_ok:         numpy.ndarray
    :param  row_first:      the row of row_tan[0]
    :type   row_first:      int
    :param  table:          the projected kernel's table (ProjectedKernel.interp.y), linearly interpolated
    :type   table:          numpy.ndarray
    :param  table_step:     the step of the table
    :type   table_step:     float
    :param  task_particle:  the particle of each task, an index into batch
    :type   task_particle:  numpy.ndarray
    :param  task_lo:        first column of each task, counted from the particle's first column
    :type   task_lo:        numpy.ndarray
    :param  task_hi:        column after the last of each task, counted from the particle's first column
    :type   task_hi:        numpy.ndarray
    :param  row_lo:         first row of the kernel found, for each of the batch's particles
    :type   row_lo:         numpy.ndarray
    :param  row_hi:         row after the last of the kernel found, for each of the batch's particles
    :type   row_hi:         numpy.ndarray
    """
    for t in prange(len(task_particle)):
        k = task_particle[t]
        p = batch[k]
        span = spans[p]
        first = pixel_i[p] - span
        width = 2 * span + 1
        if keep[k]:  # the particle's weights in the batch's buffer
            weights = buffer[offsets[k] : offsets[k] + width * width].reshape((width, width))
        else:
            weights = buffer[0:0].reshape((0, 0))
        max_chord = 2.0 * np.sin(0.5 * min(search_radius[p], np.pi))

        partial[t] = _kernel_sum(
            map_values, buffer, offsets[k], keep[k], frame[p, 0], frame[p, 1], frame[p, 2], angular_hsml[p], max_chord,
            pixel_i[p], pixel_j[p], span,
            col_tan, col_ok, col_first, row_tan, row_ok, row_first,
            table, table_step, first + task_lo[t], first + task_hi[t], row_lo[k], row_hi[k], 0.0,
        )  # fmt: skip


def _batch_add(
    map_values, buffer, batch, offsets, keep, totals, values, frame, search_radius, angular_hsml, pixel_i, pixel_j,
    spans, col_tan, col_ok, col_first, row_tan, row_ok, row_first, table, table_step, band_edges, nr_threads,
):  # fmt: skip
    """
    Add a batch of particles to the map.

    Thread t adds to bands t, t + nr_threads, and so on.
    No two threads write to the same pixels, so the map is not copied. The weights not kept are found again, in each
    band.

    :param  map_values:     the map, shape (nx, ny), updated in place
    :type   map_values:     numpy.ndarray
    :param  buffer:         the batch's weights, see _batch_weights
    :type   buffer:         numpy.ndarray
    :param  batch:          the particles of the batch
    :type   batch:          numpy.ndarray
    :param  offsets:        start of each of the batch's particles' weights in buffer
    :type   offsets:        numpy.ndarray
    :param  keep:           whether each of the batch's particles' weights are kept in buffer
    :type   keep:           numpy.ndarray
    :param  totals:         sum of the kernel over all the pixels of each of the batch's particles
    :type   totals:         numpy.ndarray
    :param  values:         value of each particle
    :type   values:         numpy.ndarray
    :param  frame:          directions of the particles in the beam's frame, see GnomonicGeometry.frame
    :type   frame:          numpy.ndarray
    :param  search_radius:  angular radius [radian] within which each particle updates pixels
    :type   search_radius:  numpy.ndarray
    :param  angular_hsml:   angular smoothing length [radian] of each particle
    :type   angular_hsml:   numpy.ndarray
    :param  pixel_i:        column of each particle's pixel
    :type   pixel_i:        numpy.ndarray
    :param  pixel_j:        row of each particle's pixel
    :type   pixel_j:        numpy.ndarray
    :param  spans:          number of pixels searched each side of each particle's pixel
    :type   spans:          numpy.ndarray
    :param  col_tan:        tan of the angle x of each column's centre, from column col_first (see _deposit_grid)
    :type   col_tan:        numpy.ndarray
    :param  col_ok:         True for the columns within 90 deg of the axis (the others have no pixels)
    :type   col_ok:         numpy.ndarray
    :param  col_first:      the column of col_tan[0]
    :type   col_first:      int
    :param  row_tan:        tan of the angle y of each row's centre, from row row_first
    :type   row_tan:        numpy.ndarray
    :param  row_ok:         True for the rows within 90 deg of the axis
    :type   row_ok:         numpy.ndarray
    :param  row_first:      the row of row_tan[0]
    :type   row_first:      int
    :param  table:          the projected kernel's table (ProjectedKernel.interp.y), linearly interpolated
    :type   table:          numpy.ndarray
    :param  table_step:     the step of the table
    :type   table_step:     float
    :param  band_edges:     first column of each band, and the number of columns, shape (nb + 1,)
    :type   band_edges:     numpy.ndarray
    :param  nr_threads:     number of threads
    :type   nr_threads:     int
    """
    nx, ny = map_values.shape
    nr_bands = len(band_edges) - 1
    for t in prange(nr_threads):
        for band in range(t, nr_bands, nr_threads):
            col_lo, col_hi = band_edges[band], band_edges[band + 1]
            for k in range(len(batch)):
                p = batch[k]
                i0, j0, span = pixel_i[p], pixel_j[p], spans[p]
                if i0 + span < col_lo or i0 - span >= col_hi:
                    continue

                if totals[k] <= 0.0:  # no pixel centre within its search radius: all in its own pixel
                    if col_lo <= i0 < col_hi and 0 <= j0 < ny:
                        map_values[i0, j0] += values[p]
                    continue
                scale = values[p] / totals[k]

                if keep[k]:  # add scale times its weights kept in the buffer, in the band's columns on the map
                    width = 2 * span + 1

                    for i in range(max(col_lo, i0 - span, 0), min(col_hi, i0 + span + 1, nx)):
                        row = offsets[k] + (i - i0 + span) * width - j0 + span
                        for j in range(max(0, j0 - span), min(ny, j0 + span + 1)):
                            w = buffer[row + j]
                            if w > 0.0:
                                map_values[i, j] += scale * w

                else:
                    max_chord = 2.0 * np.sin(0.5 * min(search_radius[p], np.pi))
                    _kernel_sum(
                        map_values, buffer, 0, False, frame[p, 0], frame[p, 1], frame[p, 2], angular_hsml[p], max_chord,
                        i0, j0, span,
                        col_tan, col_ok, col_first, row_tan, row_ok, row_first, table, table_step,
                        max(col_lo, i0 - span),
                        min(col_hi, i0 + span + 1),
                        max(0, j0 - span), min(ny, j0 + span + 1), scale,
                    )  # fmt: skip


def _batch_starts(sizes, capacity):
    """
    Returns the first particle of each batch of consecutive particles whose sizes sum to at most capacity (the
    sizes are at most capacity).

    :param  sizes:      size of each particle's kernel in the buffer
    :type   sizes:      numpy.ndarray
    :param  capacity:   size of the buffer
    :type   capacity:   int
    """
    starts = np.zeros(len(sizes), dtype=np.int64)
    nr_batches, used = 1, 0
    for k in range(1, len(sizes)):
        used += sizes[k - 1]
        if used + sizes[k] > capacity:
            starts[nr_batches] = k
            nr_batches += 1
            used = 0
    return starts[:nr_batches]


if _HAVE_NUMBA:
    _kernel_sum = njit(cache=True, fastmath=True)(_kernel_sum)
    _batch_weights = njit(parallel=True, cache=True, fastmath=True)(_batch_weights)
    _batch_add = njit(parallel=True, cache=True, fastmath=True)(_batch_add)
    _batch_starts = njit(cache=True)(_batch_starts)


def _band_edges(nx, pixel_i, spans, particles, nr_bands):
    """
    Returns the edges of up to nr_bands bands of columns with about the same work each, shape (nb + 1,): the work in a
    column is the number of pixels of the particles reaching it in that column (2 span + 1 for each).

    :param  nx:         number of columns of the map
    :type   nx:         int
    :param  pixel_i:    column of each particle's pixel
    :type   pixel_i:    numpy.ndarray
    :param  spans:      number of pixels searched each side of each particle's pixel
    :type   spans:      numpy.ndarray
    :param  particles:  the particles added
    :type   particles:  numpy.ndarray
    :param  nr_bands:   the number of bands wanted
    :type   nr_bands:   int
    """
    nr_bands = min(nr_bands, nx)
    if nr_bands <= 1:
        return np.array([0, nx], dtype=np.int64)
    first_column = np.clip(pixel_i - spans, 0, nx - 1)[particles]
    last_column = np.clip(pixel_i + spans, 0, nx - 1)[particles]
    rows = 2.0 * spans[particles] + 1.0
    starting = np.bincount(first_column, weights=rows, minlength=nx + 1)
    work = np.cumsum(starting - np.bincount(last_column + 1, weights=rows, minlength=nx + 1))[:nx]
    cumulative = np.cumsum(work)
    shares = np.arange(1, nr_bands) * (cumulative[-1] / nr_bands)
    edges = np.unique(np.concatenate([[0], np.searchsorted(cumulative, shares, side="right") + 1, [nx]]))
    return edges[edges <= nx].astype(np.int64)


def _grid_reach(frame, search_radius, x0, y0, step, single_radius, shape):
    """
    Returns which particles reach a gnomonic map, each particle's closest pixel centre pixel and the number of pixels it
    searches each side of it (0 if all its value goes to its own pixel).

    :param  frame:          directions of the particles in the beam's frame (u, v, b), unit vectors, shape (N, 3)
    :type   frame:          numpy.ndarray
    :param  search_radius:  angular radius [radian] within which each particle updates pixels
    :type   search_radius:  numpy.ndarray
    :param  x0:             angle x [radian] of the grid's first edge
    :type   x0:             float
    :param  y0:             angle y [radian] of the grid's first edge
    :type   y0:             float
    :param  step:           width of the pixels [radian]
    :type   step:           float
    :param  single_radius:  particles with a smaller search radius add all of their value to their own pixel
    :type   single_radius:  float
    :param  shape:          the grid's number of pixels along x and y
    :type   shape:          tuple
    """
    with np.errstate(invalid="ignore"):
        pixel_i = np.floor((np.arctan2(frame[:, 0], frame[:, 2]) - x0) / step)
        pixel_j = np.floor((np.arctan2(frame[:, 1], frame[:, 2]) - y0) / step)
    spans = np.where(search_radius < single_radius, 0.0, np.floor(1.2 * search_radius / step) + 2.0)
    nx, ny = shape
    reach = (frame[:, 2] > 0.0) & (pixel_i + spans >= 0) & (pixel_i - spans < nx)
    reach &= (pixel_j + spans >= 0) & (pixel_j - spans < ny)
    return reach, pixel_i, pixel_j, spans


def _deposit_grid(
    map_values, frame, values, search_radius, angular_hsml, x0, y0, step, single_radius, table, table_step, totals=None
):
    """
    Add particles to a gnomonic map map with numba on the threads SWIFTLET may use, otherwise in Python (slowly).

    The smoothed particles are added in batches of those whose kernels fit in TILES_SPLIT_GLOBALS[2] values: the kernels
    are found on all the threads, a few columns of a particle on each (_batch_weights), then added to the map, each
    thread to its own bands of columns (_batch_add, up to TILES_SPLIT_GLOBALS[0] bands for each thread, with about the
    same work
    each). No thread copies the map: the memory needed is that of the map, of the batch's kernels and of a few values
    per particle. A particle whose kernel alone has more than TILES_SPLIT_GLOBALS[2] pixels has it found twice instead
    of kept.

    Each particle's weights are normalised by the sum of its kernel over all its pixels, on and beyond the map. Given
    totals, the sums already known (from another region of the same lattice) are used, and the kernel is found only at
    the map's pixels; the others are found and set in totals, for the next regions.

    :param  map_values:     the map, shape (nx, ny), updated in place
    :type   map_values:     numpy.ndarray
    :param  frame:          directions of the particles in the beam's frame (u, v, b), unit vectors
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
    :param  table:          the projected kernel's table (ProjectedKernel.interp.y), linearly interpolated
    :type   table:          numpy.ndarray
    :param  table_step:     the step of the table
    :type   table_step:     float
    :param  totals:         sum of each particle's kernel over all its pixels, negative if not known yet.
                            The totals are shared between the sub-regions of a lattice, so each sum is found once
    :type   totals:         numpy.ndarray
    """
    nx, ny = map_values.shape

    reach, pixel_i, pixel_j, spans = _grid_reach(frame, search_radius, x0, y0, step, single_radius, (nx, ny))
    # the pixels of the particles not reaching the map (which add nothing) set to 0, to keep the integers small
    pixel_i = np.where(reach, pixel_i, 0).astype(np.int64)
    pixel_j = np.where(reach, pixel_j, 0).astype(np.int64)
    spans = np.where(reach, spans, 0).astype(np.int64)

    # the particles adding all of their value to their own pixel (on the map: they reach it)
    own = reach & (spans == 0)
    np.add.at(map_values, (pixel_i[own], pixel_j[own]), values[own])
    smoothed = np.flatnonzero(reach & (spans > 0))
    if len(smoothed) == 0:
        return

    nr_threads = 1
    if _HAVE_NUMBA:
        from .threads import limit_numba_threads

        nr_threads = max(1, limit_numba_threads())
    band_edges = _band_edges(nx, pixel_i, spans, smoothed, TILES_SPLIT_GLOBALS[0] * nr_threads if nr_threads > 1 else 1)

    # tan of the angles of the centres of the columns and rows the particles' kernels reach (and of the map), once
    # (no infinities as markers: fastmath assumes none)
    col_first = int(min(0, np.min(pixel_i[smoothed] - spans[smoothed])))
    row_first = int(min(0, np.min(pixel_j[smoothed] - spans[smoothed])))
    col_end = int(max(nx, np.max(pixel_i[smoothed] + spans[smoothed]) + 1))
    row_end = int(max(ny, np.max(pixel_j[smoothed] + spans[smoothed]) + 1))
    xc = x0 + (np.arange(col_first, col_end) + 0.5) * step
    yc = y0 + (np.arange(row_first, row_end) + 0.5) * step
    col_ok, row_ok = np.abs(xc) < 0.5 * np.pi, np.abs(yc) < 0.5 * np.pi
    col_tan, row_tan = np.tan(np.where(col_ok, xc, 0.0)), np.tan(np.where(row_ok, yc, 0.0))

    # batches of particles whose kernels fit in the buffer (a larger kernel is not kept, and alone in its batch)
    widths = 2 * spans[smoothed] + 1
    sizes = widths.astype(np.float64) ** 2
    keep_all = sizes <= TILES_SPLIT_GLOBALS[2]
    kept_sizes = np.where(keep_all, sizes, 0.0).astype(np.int64)
    batch_starts = np.append(_batch_starts(kept_sizes, TILES_SPLIT_GLOBALS[2]), len(smoothed))
    buffer = np.zeros(min(int(np.sum(kept_sizes)), TILES_SPLIT_GLOBALS[2]))

    # start iterating through batches
    for start, end in zip(batch_starts[:-1], batch_starts[1:]):
        batch = smoothed[start:end]
        keep = keep_all[start:end]
        offsets = np.cumsum(kept_sizes[start:end]) - kept_sizes[start:end]

        # the kernel is found at all of a particle's pixels if its sum isn't known, otherwise at those on the map only
        width = widths[start:end]
        known = np.zeros(len(batch), dtype=bool) if totals is None else totals[batch] >= 0.0
        first_column = pixel_i[batch] - spans[batch]

        col_lo = np.where(known, np.clip(-first_column, 0, width), 0)
        col_hi = np.where(known, np.clip(nx - first_column, 0, width), width)
        row_lo = np.where(known, 0, pixel_j[batch] - spans[batch])
        row_hi = np.where(known, ny, pixel_j[batch] + spans[batch] + 1)

        # tasks: TILES_SPLIT_GLOBALS[1] columns of a particle each
        nr_tasks = -(-(col_hi - col_lo) // TILES_SPLIT_GLOBALS[1])
        task_particle = np.repeat(np.arange(len(batch)), nr_tasks)
        first_task = np.cumsum(nr_tasks) - nr_tasks

        task_lo = (
            col_lo[task_particle] + (np.arange(task_particle.size) - first_task[task_particle]) * TILES_SPLIT_GLOBALS[1]
        )

        task_hi = np.minimum(task_lo + TILES_SPLIT_GLOBALS[1], col_hi[task_particle])
        partial = np.zeros(task_particle.size)
        _batch_weights(
            map_values, buffer, batch, offsets, keep, partial, frame, search_radius, angular_hsml, pixel_i, pixel_j,
            spans, col_tan, col_ok, col_first, row_tan, row_ok, row_first, table, table_step, task_particle, task_lo,
            task_hi, row_lo, row_hi,
        )  # fmt: skip

        sums = np.bincount(task_particle, weights=partial, minlength=len(batch))
        if totals is not None:
            sums = np.where(known, totals[batch], sums)
            totals[batch] = sums

        _batch_add(
            map_values, buffer, batch, offsets, keep, sums, values, frame, search_radius, angular_hsml, pixel_i,
            pixel_j, spans, col_tan, col_ok, col_first, row_tan, row_ok, row_first, table, table_step, band_edges,
            nr_threads,
        )  # fmt: skip


def _deposit_smoothed(map_values, geometry, vectors, values, angular_hsml, projected, particles, totals=None):
    """
    Spread particles over the pixels within their search radius.

    The pixels of each particle are found one particle at a time (due to healpy's query_disc), then the kernel is
    evaluated and normalised for all of them at once.

    :param  map_values:     the map, updated in place
    :type   map_values:     numpy.ndarray or PixelSums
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
    :param  totals:         sum of each particle's kernel over all its pixels, see HealpixGeometry.deposit
    :type   totals:         numpy.ndarray
    """
    first, end = geometry.pixel_range
    nest = geometry.nest
    known = np.zeros(len(particles), dtype=bool) if totals is None else totals[particles] >= 0.0
    pixel_parts, angle_parts, owner_parts = [], [], []
    for i, particle in enumerate(particles):
        # the pixels whose centres are within its search radius, and the angles to them from the chords between the
        # unit vectors, 2 arcsin(|a - b| / 2), which keeps their precision at small angles (arccos of the dot product
        # loses it)
        vector = vectors[particle]
        pixels = geometry._hp.query_disc(geometry.nside, vector, projected.gamma * angular_hsml[particle], nest=nest)
        chord = np.sqrt(
            np.sum((np.array(geometry._hp.pix2vec(geometry.nside, pixels, nest=nest)).T - vector) ** 2, axis=1)
        )
        angles = 2.0 * np.arcsin(np.minimum(0.5 * chord, 1.0))
        if known[i]:  # its sum is known
            inside = (pixels >= first) & (pixels < end)
            pixels, angles = pixels[inside], angles[inside]
        pixel_parts.append(pixels)
        angle_parts.append(angles)
        owner_parts.append(np.full(len(pixels), i))
    pixels = np.concatenate(pixel_parts)
    owner = np.concatenate(owner_parts)
    weights = projected(np.concatenate(angle_parts) / angular_hsml[particles][owner])

    # normalise each particle's weights so it sums to one.
    # particles with no weight (no pixel centre inside its search radius, or all at its very edge) adds its value to
    # only 1 pixel.Pixels of no weight (at the very edge of a kernel) get nothing, so a partial map holds only the
    # pixels the kernels reach
    total = np.bincount(owner, weights=weights, minlength=len(particles))
    if totals is not None:
        total = np.where(known, totals[particles], total)
        totals[particles] = total
    empty = total <= 0.0

    with np.errstate(invalid="ignore", divide="ignore"):
        added = values[particles][owner] * weights / total[owner]
    keep = ~empty[owner] & (weights > 0.0) & (pixels >= first) & (pixels < end)
    _add_to_map(map_values, pixels[keep] - first, added[keep])

    if np.any(empty):
        own = geometry._hp.vec2pix(geometry.nside, *vectors[particles[empty]].T, nest=nest)
        inside = (own >= first) & (own < end)
        _add_to_map(map_values, own[inside] - first, values[particles[empty]][inside])


class PixelSums:
    """The sorted pixels (ipix) of a partial HEALPix map and their values, which pixels are added to as values are."""

    def __init__(self, ipix, values, first=0):
        """
        :param  ipix:   HEALPix indices of the map's pixels, sorted without repeats
        :type   ipix:   numpy.ndarray
        :param  values: the map's values
        :type   values: numpy.ndarray
        :param  first:  the HEALPix index of the pixels added as 0
        :type   first:  int
        """
        self.ipix = np.asarray(ipix, dtype=np.int64)
        self.values = np.asarray(values, dtype=float)
        self.first = int(first)

    def add(self, pixels, weights):
        """
        Add weights at pixels (repeats allowed), adding the pixels not yet in the map.

        :param  pixels:     pixel of each weight, counted from first
        :type   pixels:     numpy.ndarray
        :param  weights:    the values to add
        :type   weights:    numpy.ndarray
        """
        if len(pixels) == 0:
            return
        touched, where = np.unique(pixels, return_inverse=True)
        touched = touched.astype(np.int64) + self.first
        sums = np.bincount(where.ravel(), weights=weights)
        place = np.searchsorted(self.ipix, touched)
        found = place < len(self.ipix)
        found[found] = self.ipix[place[found]] == touched[found]
        self.values[place[found]] += sums[found]
        if not np.all(found):
            self.ipix = np.insert(self.ipix, place[~found], touched[~found])
            self.values = np.insert(self.values, place[~found], sums[~found])


def _add_to_map(map_values, pixels, weights):
    """
    Add weights to the map at pixels (repeats allowed), without a temporary array the size of the map.

    :param  map_values: the map's values, or a partial map's PixelSums
    :type   map_values: numpy.ndarray or PixelSums
    :param  pixels:     pixel of each weight
    :type   pixels:     numpy.ndarray
    :param  weights:    the values to add
    :type   weights:    numpy.ndarray
    """
    if isinstance(map_values, PixelSums):
        map_values.add(pixels, weights)
        return
    if len(pixels) == 0:
        return
    if BINCOUNT_FRACTION * len(map_values) <= len(pixels):
        map_values += np.bincount(pixels, weights=weights, minlength=len(map_values))
        return
    touched, where = np.unique(pixels, return_inverse=True)
    map_values[touched] += np.bincount(where.ravel(), weights=weights)
