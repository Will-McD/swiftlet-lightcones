#!/bin/env python
"""
Make maps of the particles from SWIFTLET's snapshot lightcones.

Two kinds of map, both held by :class:`SnapshotLightconeMap`:

- HEALPix maps (:func:`make_healpix_map`), for large areas of the sky. With ``make_all_sky=False`` a partial map holds
  only the pixels the particles reach, so a beam can be mapped at a higher nside (resolution).
- Gnomonic maps (:func:`make_gnomonic_map`), a gnomonic projection about a beam's axis, for resolutions beyond HEALPix's
  and for maps of offset beams joined side by side (``join``). A grid filled with particles has at most MAX_SIDE_NPIX
  pixels a side.

Each particle adds a value, given by a function of its properties, spread over the pixels within its search radius
with weights summing to one, so the map holds the sum of the values in each pixel. For example::

    from swiftlet import Simulation, SnapshotAllSky
    from swiftlet.lightcone_maps import make_healpix_map

    def gas_mass(particle_data, ptype):
        return particle_data["Masses"]

    simulation = Simulation.from_label("L1000N1800", "HYDRO_FIDUCIAL")  # the suite is found from the label
    all_sky = SnapshotAllSky(sim)
    particles = all_sky.place_snapshot_particles_in_shell((0.0, 0.1), ["Masses"], "PartType0")
    mass_map = make_healpix_map(particles, "PartType0", gas_mass, nside=512)


A shell can be read and added piece by piece (:func:`shell_pieces`, :func:`add_pieces`), never held whole::

    properties = ["Masses", "SmoothingLengths"]
    pieces = shell_pieces(all_sky, (0.0, 0.1), "PartType0", properties, max_particles_per_read=10**7)
    add_pieces({"GasMass": mass_map}, pieces, "PartType0", {"GasMass": gas_mass})

With MPI (``comm=``) each rank fills its own part of each map with its own particles, and the particles are sent
to the ranks whose parts they reach. :func:`make_empty_maps` makes empty maps to fill with :func:`add_pieces`: several
maps at once, a gnomonic map in regions, or each rank's part.
"""

import numpy as np
import h5py
import json
from dataclasses import dataclass
from collections.abc import Iterator
import copy
import healpy as hp
import unyt
import psutil


from .map_geometry import (  # the pixels of the maps; importable from here too
    MAX_SIDE_NPIX,
    MAX_PIXEL_AREA_VARIATION,
    GnomonicGeometry,
    HealpixGeometry,
    MapCoverageWarning,
    MapDistortionWarning,
    PixelSums,
    in_lightcone_beam,
    _text,
    _warn,
    geometry_from_attributes,
    lightcone_solid_angle,
    _warn_distortion,
)
from .sph_kernels import ProjectedKernel, SPHKernel, get_kernel, kernel_from_snapshot
from .simulation_suites import Simulation
from .snapshot_cosmology import SnapshotCosmology
from . import mpi_support
from . import hdf5stream_reader
from . import snapshot_units as sw_units
from .snapshot_lightcone import SnapshotSquareBeam

__all__ = [
    "SnapshotLightconeMap",
    "shifted_beam_vector",
    "make_healpix_map",
    "make_gnomonic_map",
    "make_empty_maps",
    "shell_pieces",
    "add_pieces",
    "list_maps",
    "get_angular_hsml",
    "plan_beam_windows",
    "BeamWindow",
]


def report_rss(m):
    """Report the max RSS."""
    if psutil is not None:
        GB = 1024**3
        rss_gb = psutil.Process().memory_info().rss / GB
        print(f"RSS [{m}]: max = {rss_gb:.2f} [GB]", flush=True)


# particles whose distance is more than this many smoothing lengths use the small angle approximation
# as given by LightconeIO smoothed_maps.py
SMALL_ANGLE_DISTANCE = 10.0


# the lightcone settings that may differ between maps joined together.
BEAM_SETTING_NAMES = ("beam_vector", "ang_radius_deg", "ang_side_length_deg", "square_rotation_deg")


# the preferred map units units, defaulted to when a maps units cannot written (e.g. SWIFT's snapshot units)
PREFERRED_UNITS = {
    unyt.dimensions.mass: "Msun",
    unyt.dimensions.length: "Mpc",
    unyt.dimensions.temperature: "K",
    unyt.dimensions.dimensionless: "dimensionless",
}


# metadata of one part of the particles (a shell, a file or a piece of one), not of the lightcone.
# do not keep as metadata on the maps
PART_METADATA_NAMES = ("redshift_range", "version", "snapshot_number", "file_number", "tile", "batch")

# the lightcone settings that must match for particles to come from the same lightcone
SAME_LIGHTCONE_NAMES = (
    "lightcone_type",
    "beam_vector",
    "ang_radius_deg",
    "ang_side_length_deg",
    "square_rotation_deg",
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


# the sides of a map a map can be added on with SnapshotLightconeMap.join: add_to_side is (-x, +x, -y, +y)
JOIN_SIDES = ("-x", "+x", "-y", "+y")

# with MPI, the files a shell's maps are written to: one per rank, or one per node (see make_empty_maps)
FILE_PER = ("rank", "node")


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
    Returns the angular smoothing length [radian] of each particle.

    Positions and smoothing lengths must both be comoving, or both physical.
    Uses the small angle approximation for consistency with SWIFT.

    :param coords:  the comoving coordinates [Mpc] of the particles in the lightcone frame
    :type  coords:  unyt.array.unyt_array
    :param hsml:    the comoving smoothing length of the particles [Mpc] read from the snapshots
    :type  hsml:    unyt.array.unyt_array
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


def _simulation_of(simulation, metadata):
    """
    Returns the simulation given, or the one in the lightcone's metadata, or None if neither.

    :param  simulation: the simulation, or None
    :type   simulation: swiftlet.simulation_suites.Simulation
    :param  metadata:   the lightcone's metadata
    :type   metadata:   dict
    """
    if simulation is not None:
        return simulation
    if not metadata or metadata.get("boxsize_resolution") is None:
        return None
    from .simulation_suites import Simulation

    return Simulation.from_label(
        metadata["boxsize_resolution"],
        metadata["simulation_name"],
        simulation_suite_name=metadata.get("simulation_suite_name"),
    )


def _projected_kernel(kernel, simulation, metadata):
    """
    Returns the projected kernel given or the one from the simulation.

    :param  kernel:     the kernel (a name, SPHKernel or ProjectedKernel), or None to use the simulation's
    :type   kernel:     str or SPHKernel or swiftlet.sph_kernels.ProjectedKernel
    :param  simulation: the simulation, to read its kernel from of kernel=None
    :type   simulation: swiftlet.simulation_suites.Simulation
    :param  metadata:   the lightcone's metadata, to find the simulation from
    :type   metadata:   dict
    """
    if isinstance(kernel, ProjectedKernel):
        return kernel
    if kernel is not None:
        return ProjectedKernel(get_kernel(kernel))
    simulation = _simulation_of(simulation, metadata)
    if simulation is None:
        raise ValueError(
            "need the simulation's SPH kernel for smoothing, give kernel= (e.g. 'quartic_spline' or 'wendland_c2'), "
            "simulation=, or particles with the lightcone's metadata"
        )
    # the kernel the simulation was run with, from the HydroScheme of its z = 0 snapshot
    filename = simulation.snapshot_file(simulation.z0_snapshot, 0)
    with hdf5stream_reader.open_file(filename, simulation.remote) as snapshot:
        return ProjectedKernel(kernel_from_snapshot(snapshot))


def _shared_kernel(kernel):
    """
    Returns a kernel given by name or as an SPHKernel as one ProjectedKernel, tabulated once to share between maps.

    :param  kernel:     the kernel, or None
    :type   kernel:     str or SPHKernel or swiftlet.sph_kernels.ProjectedKernel
    """
    return ProjectedKernel(get_kernel(kernel)) if isinstance(kernel, (str, SPHKernel)) else kernel


def _comparable(value):
    """Returns a metadata value in a form that compares the same however it was stored (lists, arrays, numbers)."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return [_comparable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _beam_settings(metadata):
    """
    Returns a lightcone's beam (its type and BEAM_SETTING_NAMES) from its metadata, as numbers and lists.

    :param  metadata:   the lightcone's metadata
    :type   metadata:   dict
    """
    settings = {"lightcone_type": metadata.get("lightcone_type")}
    for name in BEAM_SETTING_NAMES:
        value = metadata.get(name)
        settings[name] = None if value is None else np.asarray(value, dtype=float).tolist()
    return settings


def _added_key(entry):
    """
    Returns what an entry of a map's record of what was added says it was filled with: particle type, redshift range,
    smoothing.

    :param  entry:  the entry
    :type   entry:  dict
    """
    return entry["particle_type"], tuple(entry["redshift_range"] or ()), bool(entry["smoothed"])


def _merge_added(added):
    """
    Returns entries of maps' records merged by what they were filled with (_added_key), their particles and sums of
    values added up: the record of maps of different beams put together.

    :param  added:  the entries of all the maps
    :type   added:  list of dict
    """
    merged = {}
    for entry in added:
        if _added_key(entry) in merged:
            merged[_added_key(entry)]["nr_particles"] += entry["nr_particles"]
            merged[_added_key(entry)]["sum_of_values"] += entry["sum_of_values"]
        else:
            merged[_added_key(entry)] = dict(entry)
    return list(merged.values())


def _check_beams_joinable(added, metadata, what):
    """
    Refuse maps filled with different particle types, shells or smoothing, or of lightcones differing in more than
    their beams.

    :param  added:      each map's record of what was added (two lists of dict)
    :type   added:      list of list
    :param  metadata:   each map's lightcone metadata (two dicts, or None)
    :type   metadata:   list of dict
    :param  what:       the maps, for the errors, e.g. "maps joined"
    :type   what:       str
    """
    keys = [sorted(_added_key(entry) for entry in entries) for entries in added]
    if keys[0] != keys[1]:
        raise ValueError(
            f"{what} must be filled with the same particle types, redshift ranges and smoothing: {keys[1]} is not "
            f"{keys[0]}"
        )
    settings = [{k: _comparable(v) for k, v in (m or {}).items() if k not in BEAM_SETTING_NAMES} for m in metadata]
    different = sorted(k for k in set(settings[0]) | set(settings[1]) if settings[0].get(k) != settings[1].get(k))
    if different:
        raise ValueError(f"{what} must be of lightcones differing only in their beams, not in {different}")


def _check_same_kernel(maps):
    """
    Refuse two maps smoothed with different kernels.

    :param  maps:   the maps
    :type   maps:   tuple of SnapshotLightconeMap
    """
    a, b = maps
    if a.kernel is not None and b.kernel is not None and a.kernel is not b.kernel:
        raise ValueError(f"the maps are smoothed with different kernels: {a.kernel.name}, {b.kernel.name}")


def _storable_units(units):
    """
    Returns the units a map is stored with.

    Use the given units if they can be written and read back, otherwise use the preferred units (PREFERRED_UNITS).

    :param  units:  the units of the values added to the map
    :type   units:  unyt.unit_object.Unit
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

        def visit(name, obj):  # a map's dataset, or a partial HEALPix map's group
            if "geometry" in obj.attrs and "added" in obj.attrs:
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
    chunk_size=None,
    make_all_sky=True,
    comm=None,
    file_per="rank",
):
    """
    Returns a HEALPix map (a SnapshotLightconeMap) of lightcone particles, all-sky or partial.

    Each particle adds ``value_function(particle_data, ptype)``, smoothed with the SPH kernel if ``smooth=True``. An
    all-sky map of a beam covering less than 45% of the sky gives a MapCoverageWarning.

    Each particle adds value_function(particle_data, ptype) to the map. With smooth=True each particle is spread over
    the pixels within its search radius  (gamma times its angular smoothing length), at its angular smoothing length.

    The SPH kernel is the one given by kernel, otherwise the one the simulation was run with, read from one of its
    snapshots (HydroScheme/Kernel function): simulation's, or that of the simulation in the particles' metadata.

    With make_all_sky=False a partial map of only the pixels the particles reach. Whilst for an all-sky map of a beam
    covering less than 45% of the sky gives a MapCoverageWarning. Using a beam to fill a all-sky HEALPix map is not
    advised as 1) if the beams on-sky area is too small it will not be visible and 2) it is inefficient as the pixels
    not within the beams area are still held in memory.

    Every MPI rank calls it with its own particles and gets its own part of the map (see make_empty_maps).

    Returns the map as a unyt array in the units of the values, shape (12 nside^2,): the sum of the values in each
    pixel.

    :param  particles:      particles from a lightcone (all-sky or beam) as a LightconeOutput
    :type   particles:      swiftlet.snapshot_lightcone.LightconeOutput
    :param  ptype:          the particle type, e.g. "PartType0"
    :type   ptype:          str
    :param  value_function: returns the value of each particle given the particle data and type, e.g. lambda data,
                            ptype: data["Masses"]
    :type   value_function: callable
    :param  nside:          HEALPix resolution
    :type   nside:          int
    :param  smooth:         If True, smooth the particles with the SPH kernel (they need SmoothingLengths), otherwise
                            add each to its own pixel
    :type   smooth:         bool
    :param  kernel:         the SPH kernel ("quartic_spline", "wendland_c2", SWIFT's name, an SPHKernel or a
                            ProjectedKernel). If None, the simulation's is used
    :type   kernel:         str or SPHKernel or swiftlet.sph_kernels.ProjectedKernel
    :param  simulation:     the simulation, to read its SPH kernel from. If None, the particles' metadata is used
    :type   simulation:     swiftlet.simulation_suites.Simulation
    :param  nest:           If True, assume nested ordering, otherwise ring ordering.
    :type   nest:           bool
    :param  chunk_size:     number of smoothed particles weighted at once. If None, DEPOSIT_CHUNK_SIZE
    :type   chunk_size:     int
    :param  make_all_sky:   If False, make a partial map with only the pixels the particles reach
    :type   make_all_sky:   bool
    :param  comm:           MPI communicator: this rank's part of the map, filled with every rank's particles. If
                            None, serial
    :type   comm:           mpi4py.MPI.Comm
    :param  file_per:       with comm, the files the map is written to: "rank" or "node", see make_empty_maps
    :type   file_per:       str
    """
    lightcone_map = make_empty_maps(
        HealpixGeometry(nside, nest=nest),
        ["map"],
        kernel=kernel,
        simulation=simulation,
        make_all_sky=make_all_sky,
        comm=comm,
        file_per=file_per,
    )["map"]
    return lightcone_map.add(particles, ptype, value_function, smooth=smooth, chunk_size=chunk_size, comm=comm)


def make_gnomonic_map(
    particles,
    ptype,
    value_function,
    pixel_size_deg=None,
    geometry=None,
    padding_deg=0.0,
    smooth=True,
    kernel=None,
    simulation=None,
    comm=None,
    file_per="rank",
):
    """
    Returns a gnomonic map of a beam lightcone's particles on a grid in the angles from its axis.


    IMPORTANT: A lightcone holds only the particles inside its beam, so the pixels near the beam's edge miss the values
    that would be added by the particles just outside the beam.

    Every MPI rank calls it with its own particles (with the lightcone's metadata, or the grid given) and gets its own
    part of the map, a band of its columns (see make_empty_maps).

    :param  particles:      particles of a beam lightcone
    :type   particles:      swiftlet.snapshot_lightcone.LightconeOutput
    :param  ptype:          the particle type, e.g. "PartType0"
    :type   ptype:          str
    :param  value_function: returns the value of each particle, see make_healpix_map
    :type   value_function: callable
    :param  pixel_size_deg: width [deg] of the pixels
    :type   pixel_size_deg: float
    :param  geometry:       the grid, in place of pixel_size_deg
    :type   geometry:       GnomonicGeometry
    :param  padding_deg:    width [deg] added on each side of the beam
    :type   padding_deg:    float
    :param  smooth:         If True, smooth the particles, otherwise add each to its own pixel
    :type   smooth:         bool
    :param  kernel:         the SPH kernel, see make_healpix_map. If None, the simulation's
    :type   kernel:         str or SPHKernel or swiftlet.sph_kernels.ProjectedKernel
    :param  simulation:     the simulation, to read its kernel from. If None, use the particles' metadata
    :type   simulation:     swiftlet.simulation_suites.Simulation
    :param  comm:           MPI communicator: this rank's part of the map, filled with every rank's particles. If
                            None, serial
    :type   comm:           mpi4py.MPI.Comm
    :param  file_per:       with comm, the files the map is written to: "rank" or "node", see make_empty_maps
    :type   file_per:       str
    """
    if (geometry is None) == (pixel_size_deg is None):
        raise TypeError("give pixel_size_deg (for a grid just covering the beam) or geometry, not both")

    if geometry is None:
        data = particles[ptype] if ptype in particles else particles
        metadata = dict(getattr(data, "metadata", None) or getattr(particles, "metadata", None) or {})
        geometry = GnomonicGeometry.from_metadata(metadata, pixel_size_deg, padding_deg=padding_deg)

    lightcone_map = make_empty_maps(
        geometry, ["map"], kernel=kernel, simulation=simulation, comm=comm, file_per=file_per
    )["map"]
    return lightcone_map.add(particles, ptype, value_function, smooth=smooth, comm=comm)


def _region_slices(geometry, offset):
    """
    Returns the index of the pixels from a sub-region in the larger map containing the sub-region.

    :param  geometry:   the geometry info contained within the sub-regions pixels
    :type   geometry:   HealpixGeometry or GnomonicGeometry
    :param  offset:     the sub-regions offset in the map
    :type   offset:     int or tuple
    """
    if isinstance(geometry, HealpixGeometry):
        return slice(offset, offset + geometry.nr_pixels)
    return tuple(slice(o, o + n) for o, n in zip(offset, geometry.shape))


def _bounding_geometry(geometries, clear_beam=False):
    """
    Returns the smallest grid (or range of HEALPix pixels) of the same lattice holding all the regions given.

    :param  geometries: the regions pixels, of one lattice
    :type   geometries: list of GnomonicGeometry
    :param  clear_beam: If True, the grid has no beam shape and is filled from its own axis (a joined map's)
    :type   clear_beam: bool
    """
    first = geometries[0]
    if not all(first.same_lattice(g) for g in geometries[1:]):
        raise ValueError("the sub-regions must be of one map's pixels (the same lattice)")

    low = [min(g.first_pixel[k] for g in geometries) for k in (0, 1)]
    high = [max(g.first_pixel[k] + g.shape[k] for g in geometries) for k in (0, 1)]
    grid = copy.copy(first)
    grid._set_window(tuple(low), tuple(int(h - lo) for h, lo in zip(high, low)))
    if clear_beam:
        grid.beam_axis, grid.beam_side_axes = grid.grid_axis, grid.grid_side_axes
        grid.ang_radius_deg = grid.ang_side_length_deg = None
    return grid


def _node_comm(comm):
    """
    Returns the communicator of the ranks on this rank's node (those sharing its memory), in the order of their ranks.

    :param  comm:   MPI communicator
    :type   comm:   mpi4py.MPI.Comm
    """
    from .mpi_support import import_mpi

    return comm.Split_type(import_mpi().COMM_TYPE_SHARED, key=comm.Get_rank())


def _rank_file(comm, file_per):
    """
    Returns this rank's file (its number, the number of files, the ranks sharing it or None if its own).

    Called by every rank and a node's file is numbered by the node's first rank, so the files follow the ranks.

    :param  comm:       MPI communicator
    :type   comm:       mpi4py.MPI.Comm
    :param  file_per:   "rank" or "node"
    :type   file_per:   str
    """
    if file_per not in FILE_PER:
        raise ValueError(f"file_per must be one of {FILE_PER}, not {file_per!r}")
    if file_per == "rank":
        return comm.Get_rank(), comm.Get_size(), None
    node = _node_comm(comm)
    first = min(node.allgather(comm.Get_rank()))
    firsts = sorted(set(comm.allgather(first)))
    return firsts.index(first), len(firsts), node


def _rank_region(whole, comm, file_per):
    """
    Returns this rank's part of a map: its file's region (see shell_file_regions), or its share of its node's file.

    :param  whole:      the whole map's pixels
    :type   whole:      HealpixGeometry or GnomonicGeometry
    :param  comm:       MPI communicator
    :type   comm:       mpi4py.MPI.Comm
    :param  file_per:   "rank" or "node"
    :type   file_per:   str
    """
    from .lightcone_map_files import shell_file_regions

    file_nr, nr_files, file_comm = _rank_file(comm, file_per)
    healpix = isinstance(whole, HealpixGeometry)
    region = shell_file_regions(whole, nr_files if healpix else (nr_files, 1))[file_nr]

    if file_comm is None or file_comm.Get_size() == 1:
        return region
    share, nr_shares = file_comm.Get_rank(), file_comm.Get_size()

    if not healpix:
        return region.regions(nr_regions=(nr_shares, 1))[share]  # a band of the file's columns

    first, end = region.pixel_range
    if end - first < nr_shares:
        raise ValueError(f"{nr_shares} ranks share a file of only {end - first} pixels")

    edges = first + (np.arange(nr_shares + 1) * (end - first)) // nr_shares

    return HealpixGeometry(region.nside, region.nest, (int(edges[share]), int(edges[share + 1])))


def make_empty_maps(
    geometry,
    names,
    kernel=None,
    simulation=None,
    units=None,
    make_all_sky=True,
    nr_regions=None,
    max_npix=None,
    comm=None,
    file_per="rank",
):
    """
    Returns empty maps of the same pixels, {name: map}, to fill from the pieces of a shell with add_pieces.

    Each map is the whole map; or, with nr_regions or max_npix, a list of the regions of a gnomonic map too large to
    fill whole (put together with SnapshotLightconeMap.from_regions); or, with comm, this MPI rank's part of the map.
    The maps share one tabulated kernel. On MPI ranks, called by every rank::

        maps = make_empty_maps(HealpixGeometry(4096), ["GasMass"], make_all_sky=False, comm=comm)
        pieces = shell_pieces(all_sky, (0.1, 0.2), "PartType0", ["Masses", "SmoothingLengths"], comm=comm)
        add_pieces(maps, pieces, "PartType0", {"GasMass": gas_mass}, comm=comm)

    A rank's part is what it writes (write_shell with comm): with file_per "rank", its own file, an equal range of an
    all-sky map's pixels or a band of a gnomonic map's columns; with "node", its share of its node's file. A partial
    map's part holds the pixels its particles reach in that range.

    :param  geometry:       the whole maps' pixels
    :type   geometry:       HealpixGeometry or GnomonicGeometry
    :param  names:          names of the maps
    :type   names:          list of str
    :param  kernel:         the SPH kernel, see SnapshotLightconeMap
    :type   kernel:         str or SPHKernel or swiftlet.sph_kernels.ProjectedKernel
    :param  simulation:     the simulation, see SnapshotLightconeMap
    :type   simulation:     swiftlet.simulation_suites.Simulation
    :param  units:          units of the maps, see SnapshotLightconeMap
    :type   units:          str or unyt.unit_object.Unit
    :param  make_all_sky:   If False, partial HEALPix maps
    :type   make_all_sky:   bool
    :param  nr_regions:     number of regions of a gnomonic map along x and y (not with comm)
    :type   nr_regions:     tuple of int
    :param  max_npix:       the most pixels along each side of a region, in place of nr_regions
    :type   max_npix:       int
    :param  comm:           MPI communicator: this rank's part of each map. If None, serial
    :type   comm:           mpi4py.MPI.Comm
    :param  file_per:       with comm, the files the maps are written to: "rank" (each rank's own) or "node"
    :type   file_per:       str
    """
    names = [names] if isinstance(names, str) else list(names)

    partial = not make_all_sky or getattr(geometry, "is_partial", False)
    if partial and not isinstance(geometry, HealpixGeometry):
        raise TypeError(f"make_all_sky=False is for a partial HEALPix map, not of {geometry!r}")

    in_regions = nr_regions is not None or max_npix is not None
    if in_regions and not isinstance(geometry, GnomonicGeometry):
        raise TypeError(
            "only gnomonic maps are made of regions: a HEALPix map of part of the sky is a partial map "
            "(make_all_sky=False)"
        )

    if in_regions and comm is not None:
        raise TypeError(
            "give nr_regions or max_npix (regions filled in serial) or comm (a part on each rank), not both"
        )

    if file_per not in FILE_PER:
        raise ValueError(f"file_per must be one of {FILE_PER}, not {file_per!r}")

    settings = dict(kernel=_shared_kernel(kernel), simulation=simulation, units=units)
    if comm is not None:
        whole = HealpixGeometry(geometry.nside, geometry.nest) if partial else geometry
        region = _rank_region(whole, comm, file_per)
        if partial:
            region = HealpixGeometry(region.nside, region.nest, region.pixel_range, ipix=np.zeros(0, dtype=np.int64))
        return {name: SnapshotLightconeMap(geometry=region, **settings) for name in names}

    if in_regions:
        regions = geometry.regions(max_npix=max_npix, nr_regions=nr_regions)
        return {name: [SnapshotLightconeMap(geometry=region, **settings) for region in regions] for name in names}

    return {name: SnapshotLightconeMap(geometry=geometry, make_all_sky=make_all_sky, **settings) for name in names}


class SnapshotLightconeMap:
    """
    A map of lightcone particles, added over several calls: a HEALPix map (all-sky or partial) or a gnomonic map.

    Each call places the particles (for one particle type) of an SnapshotAllSky lightcone into the map. The map keeps
    track of what was added:

    -   particle types
    -   redshift ranges
    -   numbers of particles
    -   sums of the particle values
    -   lightcone's metadata

    IMPORTANT: particles from two different lightcones cannot be added to the same map using this class.

    The map can be written to an HDF5 file and read back, to add to it later::

        mass_map = SnapshotLightconeMap(nside=512)
        for shell in ((0.0, 0.1), (0.1, 0.2)):
            gas = all_sky.place_snapshot_particles_in_shell(shell, ["Masses"], "PartType0")
            mass_map.add(gas, "PartType0", lambda data, ptype: data["Masses"])
        mass_map.write("maps.hdf5", "GasMass")

        # a map of a beam, with 0.01 deg pixels just covering it
        partial_map = SnapshotLightconeMap(nside=16384, make_all_sky=False)

    Values are kept in the units of the first values added, or Msun, Mpc, K or CGS for units that can't be written as
    text (e.g. SWIFT's snapshot units).
    """

    _check_size = True  # refuse a geometry too large to fill with particles

    def __init__(
        self, nside=None, nest=False, kernel=None, simulation=None, units=None, geometry=None, make_all_sky=True
    ):
        """
        :param  nside:          HEALPix resolution of an all-sky map (not with geometry)
        :type   nside:          int
        :param  nest:           If True, use nested pixel ordering of a HEALPix map, otherwise use ring ordering
        :type   nest:           bool
        :param  kernel:         the SPH kernel to smooth with.
                                If None, the kernel is found from the particles metadata.
        :type   kernel:         str or SPHKernel or swiftlet.sph_kernels.ProjectedKernel
        :param  simulation:     the simulation, to read its SPH kernel from. If None, use the particles' metadata
        :type   simulation:     swiftlet.simulation_suites.Simulation
        :param  units:          units of the map. If None, use the units of the first values added
        :type   units:          str or unyt.unit_object.Unit
        :param  geometry:       the map's pixels, in place of nside
        :type   geometry:       HealpixGeometry or GnomonicGeometry
        :param  make_all_sky:   If False, a partial HEALPix map of only the pixels the particles reach
        :type   make_all_sky:   bool
        """
        if (geometry is None) == (nside is None):
            raise TypeError("give nside for an all-sky HEALPix map, or geometry (e.g. a GnomonicGeometry), not both")
        self.geometry = HealpixGeometry(nside, nest=nest) if geometry is None else geometry
        if not make_all_sky and not getattr(self.geometry, "is_partial", False):
            whole = self.geometry
            if not isinstance(whole, HealpixGeometry) or whole.pixel_range != (0, whole.npix):
                raise TypeError(f"make_all_sky=False is for a partial HEALPix map, of nside, not of {whole!r}")
            self.geometry = HealpixGeometry(whole.nside, nest=whole.nest, ipix=np.zeros(0, dtype=np.int64))
        if self._check_size:
            self.geometry.check_fillable()

        self.values = np.zeros(self.geometry.shape, dtype=float)
        self.units = None if units is None else _storable_units(unyt.Unit(units))

        self._projected = kernel if isinstance(kernel, ProjectedKernel) else None
        self.kernel = None if kernel is None else (self._projected.kernel if self._projected else get_kernel(kernel))

        self.simulation = simulation
        self.metadata = None  # the lightcone's settings, from the first particles with metadata

        self.added = []  # one dict per call to add: particle type, redshift range, particles, sum of values, smoothed
        self.joined_beams = None  # of a map of several beams put together (see add_map): the beams' settings

    @property
    def nside(self):
        """HEALPix resolution, None for a map of a beam."""
        return getattr(self.geometry, "nside", None)

    @property
    def nest(self):
        """True for the nested HEALPix ordering, False for ring and for a gnomonic map."""
        return getattr(self.geometry, "nest", False)

    @property
    def ipix(self):
        """The HEALPix indices of a partial map's pixels, in the order of its values; None for other maps."""
        return getattr(self.geometry, "ipix", None)

    def _with_pixels(self, geometry, values):
        """
        Returns a copy of the map with other pixels and values, and the same settings and record.

        :param  geometry:   the pixels
        :type   geometry:   HealpixGeometry or GnomonicGeometry
        :param  values:     their values
        :type   values:     numpy.ndarray
        """
        new = copy.copy(self)
        new.geometry, new.values = geometry, values
        new.added = [dict(entry) for entry in self.added]
        return new

    @classmethod
    def _unchecked(cls, geometry, **settings):
        r"""
        Returns an empty map of pixels of any size, one not filled with particles (made of regions, or read).

        :param  geometry:   the pixels
        :type   geometry:   HealpixGeometry or GnomonicGeometry
        :param  \*\*settings: kernel, simulation and units, see SnapshotLightconeMap
        :type   \*\*settings: dict
        """
        lightcone_map = cls.__new__(cls)
        lightcone_map._check_size = False
        lightcone_map.__init__(geometry=geometry, **settings)
        del lightcone_map._check_size
        return lightcone_map

    def to_all_sky(self):
        """
        Returns a partial HEALPix map as an all-sky map (a new map).

        A partial map's values are placed at its pixels in the all-sky map (ipix), the other pixels are set as 0.
        """
        geometry = self.geometry
        if not isinstance(geometry, HealpixGeometry) or (
            not geometry.is_partial and geometry.pixel_range != (0, geometry.npix)
        ):
            raise TypeError(f"only a partial or all-sky HEALPix map is made all-sky, not one of {geometry!r}")
        all_sky = self._with_pixels(HealpixGeometry(geometry.nside, nest=geometry.nest), np.zeros(geometry.npix))
        all_sky.values[slice(None) if self.ipix is None else self.ipix] = self.values
        return all_sky

    def _set_pixel_sums(self, sums):
        """
        Set a partial map's pixels and values from a PixelSums.

        :param  sums:   the pixels and their values
        :type   sums:   PixelSums
        """
        first, end = self.geometry.pixel_range
        inside = len(sums.ipix) == 0 or (first <= sums.ipix[0] and sums.ipix[-1] < end)
        self.geometry = HealpixGeometry(
            self.geometry.nside,
            nest=self.geometry.nest,
            pixel_range=self.geometry.pixel_range if inside else None,
            ipix=sums.ipix,
        )
        self.values = sums.values

    @property
    def map(self):
        """Returns a copy of the map and the sum of the values in each pixel."""
        return unyt.unyt_array(self.values.copy(), self.units or "dimensionless")

    @property
    def per_steradian(self):
        """The map divided by the pixels' areas [steradian], as a unyt array."""
        return self.map / unyt.unyt_array(self.geometry.pixel_area, "sr")

    @property
    def particle_types(self):
        """Returns the particle types added to the maps, in the order they were first added."""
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

        # the map's pixels fit these particles' lightcone (e.g. a gnomonic map, a beam along its axis), every time
        self.geometry.check_lightcone(metadata)

        if self.metadata is None:
            # give a warning when the map gets its lightcone not for every shell added
            if hasattr(self.geometry, "warn_coverage"):
                self.geometry.warn_coverage(metadata)
            self.metadata = {k: v for k, v in metadata.items() if k not in PART_METADATA_NAMES}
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
        :param  z_range:    the redshift range (min, max), or None if not known
        :type   z_range:    sequence of floats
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
        self,
        particles,
        ptype,
        value_function,
        smooth=True,
        allow_overlap=False,
        chunk_size=None,
        comm=None,
    ):
        """
        Add the particles (of one type) from a lightcone to the map.

        Returns the map. To add a shell piece-by-piece, or to several maps at once (see add_pieces).
        If ``comm=``, then each MPI adds its own particles to its own part of the map (see make_empty_maps).

        :param  particles:      the particles, as place_snapshot_particles_in_shell returns them
        :type   particles:      swiftlet.snapshot_lightcone.LightconeOutput
        :param  ptype:          the particle type, e.g. "PartType0"
        :type   ptype:          str
        :param  value_function: returns the value of each particle (a unyt array) given the particle data and type
        :type   value_function: callable
        :param  smooth:         If True, smooth the particles with the SPH kernel (they need SmoothingLengths),
                                otherwise add each particle to the pixel whose centre is closest.
        :type   smooth:         bool
        :param  allow_overlap:  If True, add particles whose redshift range overlaps one of the same particle type
                                already on the map
        :type   allow_overlap:  bool
        :param  chunk_size:     the most smoothed particles a HEALPix map weights at once. If None use the default
        :type   chunk_size:     int
        :param  comm:           MPI communicator, see add_pieces. If None, serial
        :type   comm:           mpi4py.MPI.Comm
        """
        add_pieces(
            {"map": self}, [particles], ptype, {"map": value_function}, smooth, allow_overlap, chunk_size, comm=comm
        )
        return self

    def gather(self, comm, root=0):
        """
        Returns the whole map put together from every MPI rank's part.

        Called by every rank. For maps small enough to hold on one rank, large maps are written by each rank
        (write_shell).

        :param  comm:   MPI communicator
        :type   comm:   mpi4py.MPI.Comm
        :param  root:   the rank the map is returned on
        :type   root:   int
        """
        parts = comm.gather((self.geometry, self.values), root=root)
        if comm.Get_rank() != root:
            return None

        geometries = [geometry for geometry, _ in parts]
        first = geometries[0]
        if not all(first.same_lattice(g) for g in geometries[1:]):
            raise ValueError("the ranks' parts must be of one map's pixels (the same lattice)")

        if isinstance(first, HealpixGeometry):
            order = np.argsort([g.pixel_range[0] for g in geometries], kind="stable")
            parts = [parts[k] for k in order]
            values = np.concatenate([part_values for _, part_values in parts])
            if first.is_partial:  # the ranks' pixels one after the other: sorted if the ranks' ranges don't overlap
                geometry = HealpixGeometry(first.nside, first.nest, ipix=np.concatenate([g.ipix for g, _ in parts]))
            else:
                ranges = [g.pixel_range for g, _ in parts]
                if (
                    ranges[0][0] != 0
                    or ranges[-1][1] != first.npix
                    or any(a[1] != b[0] for a, b in zip(ranges[:-1], ranges[1:]))
                ):
                    raise ValueError(f"the ranks' parts must cover the map's pixels once: {ranges}")
                geometry = HealpixGeometry(first.nside, first.nest)

        else:
            geometry = _bounding_geometry(geometries)
            values = np.full(geometry.shape, np.nan)
            for part_geometry, part_values in parts:
                values[_region_slices(part_geometry, part_geometry.offset_in(geometry))] = part_values

        return self._with_pixels(geometry, values)

    def add_map(self, other, allow_overlap=False):
        """
        Add another map of the same lightcone and pixels to this one.

        The Maps must have the same nside and ordering (e.g. made of other shells, or on other MPI ranks).

        HEALPix maps are added by their pixels, so a partial map can be added to an all-sky map or to another partial
        map. Partial maps of beams that don't overlap (e.g. a survey's) are put together too, if filled with the same
        particle types, shells and smoothing. The map is then of their beams together (``joined_beams``).

        Overlap is checked at the centres of the pixels both maps hold.

        Returns the updated map.

        :param  other:          the other map
        :type   other:          SnapshotLightconeMap
        :param  allow_overlap:  If True, add it even if it holds redshift ranges of particle types already in this map
        :type   allow_overlap:  bool
        """
        geometry = self.geometry
        by_pixels = self.ipix is not None or other.ipix is not None
        if by_pixels:
            if not geometry.same_lattice(other.geometry) or other.ipix is None:
                raise ValueError(
                    f"can't add a map of {other.geometry!r} to a partial map of {geometry!r}: add a partial map to an "
                    "all-sky map (see to_all_sky) or another partial map, of the same nside and ordering"
                )
            if self.ipix is None and geometry.pixel_range != (0, geometry.npix):
                raise ValueError(
                    f"a partial map is added to an all-sky map or another partial map, not to {geometry!r}"
                )
        elif other.geometry != geometry:
            raise ValueError(f"can't add a map of {other.geometry!r} to one of {geometry!r}")

        _check_same_kernel((self, other))

        beams = [m.joined_beams or ([_beam_settings(m.metadata)] if m.metadata else []) for m in (self, other)]
        if by_pixels and all(beams) and (self.joined_beams or other.joined_beams or beams[0] != beams[1]):
            self._add_beams(other, beams)
        else:
            self._check_lightcone(other.metadata)
            if not allow_overlap:
                for entry in other.added:
                    self._check_overlap(entry["particle_type"], entry["redshift_range"])
            self.added.extend(dict(entry) for entry in other.added)

        if other.units is not None:
            if self.units is None:
                self.units = other.units

            values = unyt.unyt_array(other.values, other.units).to_value(self.units)
            if self.ipix is not None:
                sums = PixelSums(self.ipix, self.values)
                sums.add(other.ipix, values)
                self._set_pixel_sums(sums)
            elif other.ipix is not None:
                self.values[other.ipix] += values
            else:
                self.values += values

        if self.kernel is None:
            self.kernel, self._projected = other.kernel, other._projected
        return self

    def _add_beams(self, other, beams):
        """
        Check that a partial map of other beams can be put together with this map and merge both their metadata
        and beams.

        :param  other:  the other map
        :type   other:  SnapshotLightconeMap
        :param  beams:  the beams of this map and of the other (see _beam_settings)
        :type   beams:  list of two lists
        """
        import healpy as hp

        _check_beams_joinable([self.added, other.added], [self.metadata, other.metadata], "maps of different beams")
        # the pixels both maps hold, whose centres must not be in a beam of each
        common = other.ipix if self.ipix is None else np.intersect1d(self.ipix, other.ipix, assume_unique=True)
        centres = np.array(hp.pix2vec(self.geometry.nside, common, nest=self.geometry.nest)).reshape(3, -1).T
        inside = [np.zeros(len(common), dtype=bool), np.zeros(len(common), dtype=bool)]
        for k in (0, 1):
            for beam in beams[k]:
                inside[k] |= in_lightcone_beam(beam, centres)
        if np.any(inside[0] & inside[1]):
            raise ValueError(
                f"the beams of the maps overlap ({np.sum(inside[0] & inside[1])} pixel centres in both): maps of "
                "different beams are put together only if their beams don't overlap"
            )
        self.added = _merge_added(self.added + other.added)
        self.metadata = {**self.metadata, **{k: None for k in BEAM_SETTING_NAMES}}
        self.joined_beams = beams[0] + beams[1]

    def part(self, geometry):
        """
        Returns a new map of some of the map's pixels: a window of a gnomonic map's grid, or some of a partial map's
        pixels.

        The copy keeps the same settings and metadata as the original map.

        :param  geometry:   the pixels, inside the map
        :type   geometry:   HealpixGeometry or GnomonicGeometry
        """
        if self.ipix is not None or getattr(geometry, "is_partial", False):
            if not (self.geometry.same_lattice(geometry) and self.ipix is not None and geometry.is_partial):
                raise ValueError(f"the part of a partial map is some of its pixels (ipix), not {geometry!r}")
            where = np.searchsorted(self.ipix, geometry.ipix)
            if np.any(where >= len(self.ipix)) or np.any(
                self.ipix[np.minimum(where, len(self.ipix) - 1)] != geometry.ipix
            ):
                raise ValueError("the part of a partial map must be of pixels the map holds")
        else:
            where = _region_slices(geometry, geometry.offset_in(self.geometry))

        return self._with_pixels(geometry, self.values[where].copy())

    def downsample(self, factor, power=-2):
        """
        Returns the map with pixels factor times larger.

        Each new pixel is the mean of the pixels it holds times factor^-power, the same as healpy's ud_grade.
        If power=-2 (default), preserve the map's sum and the sums of the particles' values in each
        pixel (e.g. masses)
        If power=0, preserve the mean of a map whose values you have replaced by a value per pixel area or
        an average (e.g. a ratio of two maps). For values per steradian (e.g. Compton y) or ratios (e.g. a mass weighted
        temperature), downsample the maps of sums with power=-2 and then take per_steradian or the ratio.

        The grid for a gnomonic projection must start and end on whole new pixels; for HEALPix, factor is a power of
        two dividing nside, and a partial map's missing pixels count as 0.


        :param  factor: number of pixels along each side of a new pixel
        :type   factor: int
        :param  power:  the power of the pixel size the values scale with: -2 to sum, 0 to average
        :type   power:  float
        """
        factor = int(factor)
        if factor < 1:
            raise ValueError(f"factor must be at least 1, not {factor}")
        geometry = self.geometry

        if isinstance(geometry, HealpixGeometry):
            import healpy as hp

            if not geometry.is_partial and geometry.pixel_range != (0, geometry.npix):
                raise ValueError("only an all-sky or partial HEALPix map can be downsampled, not a range of pixels")
            if factor & (factor - 1) or geometry.nside % factor:
                raise ValueError(f"factor must be a power of two dividing nside {geometry.nside}, not {factor}")
            nside = geometry.nside // factor
            if geometry.is_partial:
                # the new pixel holding each pixel (in nested order) given by index // factor^2
                nested = geometry.ipix if geometry.nest else hp.ring2nest(geometry.nside, geometry.ipix)
                parents = nested // factor**2 if geometry.nest else hp.nest2ring(nside, nested // factor**2)
                ipix, where = np.unique(parents, return_inverse=True)
                values = np.bincount(where.ravel(), weights=self.values, minlength=len(ipix))
                values = values / factor**2 * float(factor) ** (-power)
                new_geometry = HealpixGeometry(nside, nest=geometry.nest, ipix=ipix)
            else:
                order = "NESTED" if geometry.nest else "RING"
                values = hp.ud_grade(self.values, nside, power=power, order_in=order, order_out=order, dtype=np.float64)
                new_geometry = HealpixGeometry(nside, nest=geometry.nest)

        else:
            first = [f / factor for f in geometry.first_pixel]
            if any(n % factor for n in geometry.shape) or any(2.0 * f != np.round(2.0 * f) for f in first):
                raise ValueError(
                    f"the grid's window (first pixel {geometry.first_pixel}, shape {geometry.shape}) does not start "
                    f"and end on whole pixels {factor} times larger"
                )

            new_geometry = copy.copy(geometry)
            new_geometry.pixel_size_deg = geometry.pixel_size_deg * factor
            new_geometry.pixel_size = np.deg2rad(new_geometry.pixel_size_deg)
            new_geometry.pixel_radius = new_geometry.pixel_size / np.sqrt(2.0)
            new_geometry._set_window(tuple(first), tuple(n // factor for n in geometry.shape))

            nx, ny = new_geometry.shape

            # the mean of each block of pixels, times factor^-power (as healpy's ud_grade): the sum for power -2
            values = self.values.reshape(nx, factor, ny, factor).mean(axis=(1, 3)) * float(factor) ** (-power)

        return self._with_pixels(new_geometry, values)

    @property
    def covered(self):
        """True for the pixels the map covers (NaN in a joined map where none of its maps did)."""
        return np.isfinite(self.values)

    def join(self, other, add_to_side):
        """
        Returns this map and another, of beams side by side, joined into one.

        The maps must be windows of the same lattice, filled with the same particle types, shells, smoothing, units and
        kernel. Meaning both maps are made from lightcones that differ only in beam_voecor but are otherwise identical
        and do not overlap.

        The joined map is the smallest rectangle holding both maps and NaN where neither covers it.
        A MapDistortionWarning is given if its pixels differ in area by more than MAX_PIXEL_AREA_VARIATION.

        :param  other:          the map added
        :type   other:          SnapshotLightconeMap
        :param  add_to_side:    1 for the side (-x, +x, -y, +y) the other is added on, 0 for the others, e.g. (0, 1, 0,
                                0)
        :type   add_to_side:    sequence of bool or int
        """
        ga, gb = self.geometry, other.geometry
        if not (isinstance(ga, GnomonicGeometry) and isinstance(gb, GnomonicGeometry)):
            raise TypeError(
                "only gnomonic maps can be joined. HEALPix maps are put together by their pixels with "
                "add_map (see make_all_sky=False)"
            )
        if not ga.same_lattice(gb):
            raise ValueError(
                f"maps are joined only on the same lattice (projection and pixels): {gb!r} is not of {ga!r}"
            )
        sides = [bool(x) for x in add_to_side]
        if len(sides) != 4 or sum(sides) != 1:
            raise ValueError(f"add_to_side marks one of the sides {JOIN_SIDES}, e.g. (0, 1, 0, 0), not {add_to_side}")
        side = JOIN_SIDES[sides.index(True)]

        _check_beams_joinable([self.added, other.added], [self.metadata, other.metadata], "maps joined")
        _check_same_kernel((self, other))

        # the joined window, and where each map is in it
        geometry = _bounding_geometry([ga, gb], clear_beam=True)
        covered_a = np.isfinite(self.values)
        where_a = _region_slices(ga, ga.offset_in(geometry))
        where_b = _region_slices(gb, gb.offset_in(geometry))
        covered = np.zeros(geometry.shape, dtype=bool)
        covered[where_a] = covered_a
        if np.any(covered[where_b]):
            raise ValueError(f"the map added overlaps the pixels this map covers: {gb!r} and {ga!r}")

        # the map added must lie against this map's pixels on the side given: this map's covered pixels just beyond its
        # edge on the other side
        ia, ja = (int(o) for o in gb.offset_in(geometry))
        nx, ny = gb.shape
        beyond = {
            "+x": (slice(ia - 1, ia), slice(ja, ja + ny)),
            "-x": (slice(ia + nx, ia + nx + 1), slice(ja, ja + ny)),
            "+y": (slice(ia, ia + nx), slice(ja - 1, ja)),
            "-y": (slice(ia, ia + nx), slice(ja + ny, ja + ny + 1)),
        }[side]
        if min(beyond[0].start, beyond[1].start) < 0 or not np.any(covered[beyond]):
            raise ValueError(f"the map added is not against the pixels of this map on its {side} side")

        units = self.units or other.units
        values = np.full(geometry.shape, np.nan)
        values[where_a] = self.values
        if units is None or other.units is None:
            values[where_b] = other.values
        else:
            values[where_b] = unyt.unyt_array(other.values, other.units).to_value(units)

        joined = self._with_pixels(geometry, values)
        joined.units = units
        if joined.kernel is None:
            joined.kernel, joined._projected = other.kernel, other._projected
        joined.metadata = None if self.metadata is None else {**self.metadata, **{k: None for k in BEAM_SETTING_NAMES}}
        joined.added = _merge_added(self.added + other.added)

        _warn_distortion(geometry)
        return joined

    @property
    def redshift_range(self):
        """Return the redshift range of particles added, None if not known."""
        ranges = [entry["redshift_range"] for entry in self.added if entry.get("redshift_range") is not None]
        if not ranges:
            return None
        return [min(r[0] for r in ranges), max(r[1] for r in ranges)]

    @classmethod
    def from_regions(cls, region_maps, geometry=None):
        """
        Returns one map of the regions of a gnomonic map filled with the same particles (see make_empty_maps).

        :param  region_maps:    the sub-regions of a whole map.
        :type   region_maps:    list of SnapshotLightconeMap
        :param  geometry:       the map's pixels. If None, the smallest grid (or range of HEALPix pixels) holding the
                                maps sub-regions
        :type   geometry:       HealpixGeometry or GnomonicGeometry
        """
        region_maps = list(region_maps)
        if not region_maps:
            raise ValueError("no regions")
        first = region_maps[0]
        if not isinstance(first.geometry, GnomonicGeometry):
            raise TypeError(
                "only gnomonic maps are made of regions: HEALPix maps are put together by their pixels with add_map "
                "(see make_all_sky=False)"
            )
        if geometry is None:
            geometry = _bounding_geometry([region.geometry for region in region_maps])
        for region in region_maps[1:]:
            if region.added != first.added or region.kernel is not first.kernel:
                raise ValueError(
                    "the sub-regions of a map must be filled with the same particles and kernel: these differ in what "
                    f"was added ({region.added} and {first.added}) or kernel"
                )
            region_settings = {k: _comparable(v) for k, v in (region.metadata or {}).items()}
            if region_settings != {k: _comparable(v) for k, v in (first.metadata or {}).items()}:
                raise ValueError("the sub-regions of a map must be of the same lightcone")

        # a map made of regions may be larger than one filled with particles
        lightcone_map = cls._unchecked(geometry, kernel=first._projected or first.kernel, simulation=first.simulation)
        covered = np.zeros(geometry.shape, dtype=np.int8)
        for region in region_maps:
            offset = region.geometry.offset_in(geometry)
            where = _region_slices(region.geometry, offset)
            values = region.values if region.units is None else unyt.unyt_array(region.values, region.units)
            if first.units is not None:
                values = values.to_value(first.units)
            lightcone_map.values[where] = values
            covered[where] += 1

        if not np.all(covered == 1):
            raise ValueError(
                f"the sub-regions must cover the map's {geometry.nr_pixels} pixels only once: {np.sum(covered == 0)} "
                f"pixels are covered once and {np.sum(covered > 1)} pixels are covered more than once"
            )

        lightcone_map.units = first.units
        lightcone_map.metadata = None if first.metadata is None else dict(first.metadata)
        lightcone_map.added = [dict(entry) for entry in first.added]
        return lightcone_map

    def write(self, filename, name, overwrite=False, compression="gzip"):
        """
        Write the map to a HDF5 file, with its settings and the lightcone's metadata as attributes.

        A partial map is written as the group name holding ipix (with attributes nside and order) and values. Other maps
        in the file are kept.
        To place the partial map in an all-sky map: ``all_sky[group["ipix"][...]] = group["values"][...]``.


        :param  filename:       the HDF5 file
        :type   filename:       str
        :param  name:           name of the map's dataset (or group), e.g. "GasMass" (may hold groups, e.g.
                                "shell_0/GasMass")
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

            self._write_values(outfile, name, compression)

    def _write_values(self, outfile, name, compression):
        """
        Write the map's values and attributes as the dataset name (a partial map's as a group), and return it.

        :param  outfile:        the open file (or group)
        :type   outfile:        h5py.File or h5py.Group
        :param  name:           name of the dataset (or group)
        :type   name:           str
        :param  compression:    HDF5 compression of the datasets (e.g. "gzip"), or None
        :type   compression:    str
        """

        def create(group, dataset_name, data):

            options = {} if compression is None else {"compression": compression, "shuffle": True}
            return group.create_dataset(dataset_name, data=data, **(options if np.size(data) else {}))

        if self.ipix is None:
            written = create(outfile, name, self.values)
        else:
            written = outfile.create_group(name)
            ipix = create(written, "ipix", self.ipix)
            for attr, value in self.geometry.ipix_attributes().items():
                ipix.attrs[attr] = value
            create(written, "values", self.values)
        self._write_attributes(written)
        return written

    def _write_attributes(self, dataset):
        """
        Write the map's settings as attributes: pixels, units, kernel, what was added and the lightcone's metadata.

        :param  dataset:    the map's dataset
        :type   dataset:    h5py.Dataset
        """
        from .snapshot_lightcone import write_lightcone_metadata

        write_lightcone_metadata(dataset, self.metadata or {})
        dataset.attrs["Units"] = str(self.units or "dimensionless")
        for attr, value in self.geometry.attributes().items():
            dataset.attrs[attr] = value
        dataset.attrs["SPH kernel"] = "none" if self.kernel is None else self.kernel.name
        dataset.attrs["particle types"] = np.array(self.particle_types or ["none"], dtype=object)
        dataset.attrs["added"] = json.dumps(self.added)
        dataset.attrs["Description"] = "Sum of the values of the particles in each pixel (SWIFTLET)" + (
            "" if self.ipix is None else ": values, of the HEALPix pixels ipix"
        )
        if self.joined_beams:
            dataset.attrs["joined_beams"] = json.dumps(self.joined_beams)

    @classmethod
    def read(cls, filename, name, simulation=None):
        """
        Returns a map written by write.

        :param  filename:   the HDF5 file
        :type   filename:   str
        :param  name:       name of the map's dataset (or group, of a partial HEALPix map)
        :type   name:       str
        :param  simulation: the simulation, to read its SPH kernel from if the map has none yet
        :type   simulation: swiftlet.simulation_suites.Simulation
        """
        import h5py

        with h5py.File(filename, "r") as infile:
            if name not in infile:
                raise KeyError(f"no map {name} in {filename}: it has {list_maps(filename)}")
            dataset = infile[name]
            written = infile[name]
            if isinstance(written, h5py.Group):  # a partial HEALPix map
                geometry = geometry_from_attributes(written.attrs, written["ipix"])
                lightcone_map = cls._empty_like_dataset(written, geometry, simulation)
                lightcone_map.values[:] = written["values"][...]
            else:
                lightcone_map = cls._empty_like_dataset(written, geometry_from_attributes(written.attrs), simulation)
                lightcone_map.values[:] = written[...]
        return lightcone_map

    @classmethod
    def _empty_like_dataset(cls, dataset, geometry, simulation=None):
        """
        Returns an empty map of the given pixels, with the settings of a map written.

        :param  dataset:    the map's dataset or group (written by write, or lightcone_map_files.write_shell_file)
        :type   dataset:    h5py.Dataset or h5py.Group
        :param  geometry:   the pixels of the map returned
        :type   geometry:   HealpixGeometry or GnomonicGeometry
        :param  simulation: the simulation, to read its SPH kernel from if the map has none yet
        :type   simulation: swiftlet.simulation_suites.Simulation
        """
        from .snapshot_lightcone import read_lightcone_metadata

        attrs = dataset.attrs
        kernel = _text(attrs["SPH kernel"])
        lightcone_map = cls._unchecked(
            geometry, kernel=None if kernel == "none" else kernel, simulation=simulation, units=_text(attrs["Units"])
        )
        lightcone_map.metadata = read_lightcone_metadata(dataset) or None
        lightcone_map.added = json.loads(_text(attrs["added"]))
        lightcone_map.joined_beams = json.loads(_text(attrs["joined_beams"])) if "joined_beams" in attrs else None
        return lightcone_map


def shell_pieces(
    lightcone,
    redshift_range,
    ptype,
    property_names,
    use_snapshots=None,
    max_particles_per_read=None,
    comm=None,
) -> Iterator:
    """
    Yields the particles of a lightcone piece-by-piece.

    Every file found by gather_files is read by iter_file_pieces, one batch of max_particles_per_read particles at a
    time (a piece per batch and region of the lightcone). Fill maps with them by add_pieces.


    :param  lightcone:              the lightcone (SnapshotAllSky, SnapshotBeam, SnapshotSquareBeam)
    :type   lightcone:              swiftlet.snapshot_lightcone.SnapshotLightcone
    :param  redshift_range:         minimum and maximum redshift of the shell
    :type   redshift_range:         sequence of two floats
    :param  ptype:                  the particle type, e.g. "PartType0"
    :type   ptype:                  str
    :param  property_names:         the properties the maps need, and "SmoothingLengths" to smooth
    :type   property_names:         list of str
    :param  use_snapshots:          snapshot numbers to use, see gather_files
    :type   use_snapshots:          list of int
    :param  max_particles_per_read: the most particles read at once. If None, each file whole
    :type   max_particles_per_read: int
    :yield:                         the particles of each piece, with the lightcone's metadata (see iter_file_pieces)
    :ytype:                         swiftlet.snapshot_lightcone.LightconeOutput
    :param  comm:                   MPI communicator, for this rank's share of the files. If None, every file
    :type   comm:                   mpi4py.MPI.Comm
    """
    if comm is None:
        file_numbers = range(lightcone.gather_files(ptype, redshift_range, use_snapshots)[0])
    else:
        plans = lightcone._gather_files_for_ptype(ptype, redshift_range, use_snapshots, comm=comm).plans
        file_numbers = lightcone._assign_files_to_ranks([plan.nr_placed for plan in plans], comm.Get_size())
        file_numbers = file_numbers[comm.Get_rank()]

    for file_number in file_numbers:
        yield from lightcone.iter_file_pieces(
            file_number, ptype, property_names, max_particles_per_read=max_particles_per_read
        )


def _redshift_range_of(metadata):
    """
    Returns the redshift range in a lightcone's metadata as a list of two floats, or None.

    :param  metadata:   the metadata
    :type   metadata:   dict
    """
    z_range = metadata.get("redshift_range")
    return None if z_range is None else [float(z) for z in np.ravel(z_range)]


def _start_pieces(groups, data, metadata, ptype, smooth, allow_overlap):
    """
    Check the first piece of a lightcone against every sub-region of the maps, and give the sub-regions of each map one
    kernel.

    The lightcone, overlap and properties are checked before anything is added.

    Returns the lightcones redshift range.

    :param  groups:         the regions of each map, {name: list of SnapshotLightconeMap}
    :type   groups:         dict
    :param  data:           the particle data of the first piece
    :type   data:           dict
    :param  metadata:       its metadata
    :type   metadata:       dict
    :param  ptype:          the particle type
    :type   ptype:          str
    :param  smooth:         If True, the particles are smoothed
    :type   smooth:         bool
    :param  allow_overlap:  see SnapshotLightconeMap.add
    :type   allow_overlap:  bool
    """
    if "Coordinates" not in data:
        raise KeyError(f"the {ptype} particles have no Coordinates")
    if smooth and "SmoothingLengths" not in data:
        raise KeyError(
            f"the {ptype} particles have no SmoothingLengths to smooth them with (SWIFTLET gives none for dark "
            "matter): give smooth=False, or read SmoothingLengths"
        )

    z_range = _redshift_range_of(metadata)
    for regions in groups.values():
        for region in regions:
            region._check_lightcone(metadata)
            if not allow_overlap:
                region._check_overlap(ptype, z_range)

    if smooth:
        found = []  # the kernels found for maps given the same kernel (or none) and simulation: one for all
        for name, regions in groups.items():
            given = (regions[0].kernel, regions[0].simulation)
            if regions[0]._projected is None:
                same = [p for kernel, simulation, p in found if kernel is given[0] and simulation is given[1]]
                if same:
                    regions[0].kernel, regions[0]._projected = same[0].kernel, same[0]
            projected = regions[0]._projected_kernel(metadata)
            found.append((*given, projected))
            for region in regions[1:]:
                if (
                    region._projected is not projected
                    and region.kernel is not None
                    and region.kernel is not projected.kernel
                ):
                    raise ValueError(f"the regions of map {name} must be smoothed with the same kernel")
                region.kernel, region._projected = projected.kernel, projected

    return z_range


def add_pieces(maps, pieces, ptype, value_functions, smooth=True, allow_overlap=False, chunk_size=None, comm=None):
    """
    Add the particles from one lightcone, given piece by piece, to several maps, and return the number of particles
    added.

    Each map is a whole map or the regions of a gnomonic map's grid. The maps are the same as if the
    particles were added at once, each recording the shell once. Each region gets only the particles reaching it. All
    the regions are held at once: to fill more, use several passes (see lightcone_map_files.write_shell_from_pieces)::

        maps = {"GasMass": make_empty_maps(geometry, nr_regions=(2, 2))}
        pieces = shell_pieces(beam, (0.1, 0.2), "PartType0", ["Masses", "SmoothingLengths"])
        add_pieces(maps, pieces, "PartType0", {"GasMass": gas_mass})

    Returns the number of particles added (of all the pieces).


    :param  maps:               the maps to fill, {name: map, or list of the region maps of one map}
    :type   maps:               dict
    :param  pieces:             the pieces of one shell of one lightcone
    :type   pieces:             iterable of swiftlet.snapshot_lightcone.LightconeOutput
    :param  ptype:              the particle type
    :type   ptype:              str
    :param  value_functions:    function giving the value each particle adds to each map, {name: function}
    :type   value_functions:    dict
    :param  smooth:             If True, smooth the particles
    :type   smooth:             bool
    :param  allow_overlap:      see SnapshotLightconeMap.add
    :type   allow_overlap:      bool
    :param  chunk_size:         see SnapshotLightconeMap.add
    :type   chunk_size:         int
    :param  comm:               MPI communicator, called by every rank. If None, serial
    :type   comm:               mpi4py.MPI.Comm
    """
    if set(maps) != set(value_functions):
        raise KeyError(f"give a value function for each map: maps {sorted(maps)}, functions {sorted(value_functions)}")

    groups = {
        name: [regions] if isinstance(regions, SnapshotLightconeMap) else list(regions)
        for name, regions in maps.items()
    }
    for name, regions in groups.items():
        if not regions:
            raise ValueError(f"no regions for map {name}")
        if not all(regions[0].geometry.same_lattice(region.geometry) for region in regions[1:]):
            raise ValueError(f"the regions of map {name} must be of one map's pixels (the same lattice)")
        if len(regions) > 1 and any(region.ipix is not None for region in regions):
            raise ValueError(f"a partial map is filled whole: give map {name} alone, not in a list of regions")

    if comm is not None:
        return _add_pieces_on_ranks(groups, pieces, ptype, value_functions, smooth, allow_overlap, chunk_size, comm)

    totals = {name: [0, 0.0] for name in groups}  # particles and sum of values of each map

    z_range = None
    first = True
    for piece in pieces:
        z_range, coordinates, angular_hsml, values = _read_piece(
            groups, piece, ptype, value_functions, smooth, allow_overlap, None if first else z_range
        )
        first = False
        nr = len(coordinates)
        if nr == 0:
            continue

        for name, regions in groups.items():
            # in the map's units (those of the first values added)
            units = next((t.units for t in regions if t.units is not None), None) or _storable_units(values[name].units)
            for region in regions:
                region.units = region.units or units

            values[name] = np.asarray(values[name].to_value(units), dtype=float)
            totals[name][0] += nr
            totals[name][1] += float(np.sum(values[name]))
        _deposit_piece(groups, coordinates, angular_hsml, values, chunk_size)
    if first:
        return 0
    _record_shell(groups, ptype, z_range, totals, smooth)
    return int(next(iter(totals.values()))[0])


def _raise_on_every_rank(comm, error):
    """
    Raise an error on every MPI rank if any rank has an error.

    :param  comm:   MPI communicator
    :type   comm:   mpi4py.MPI.Comm
    :param  error:  this rank's error, or None
    :type   error:  Exception
    """
    errors = comm.allgather(None if error is None else f"{type(error).__name__}: {error}")
    if error is not None:
        raise error

    failed = [(rank, text) for rank, text in enumerate(errors) if text is not None]
    if failed:
        raise RuntimeError(f"MPI rank {failed[0][0]} failed: {failed[0][1]}")


def _routing_geometry(geometry):
    """
    Returns the pixels from an MPI rank's part of a map so particles can be sent to the rank.

    :param  geometry:   the part's pixels
    :type   geometry:   HealpixGeometry or GnomonicGeometry
    """
    if getattr(geometry, "is_partial", False):
        return HealpixGeometry(geometry.nside, nest=geometry.nest, pixel_range=geometry.pixel_range)

    return geometry


def _add_pieces_on_ranks(groups, pieces, ptype, value_functions, smooth, allow_overlap, chunk_size, comm):
    """
    add_pieces on MPI ranks, and return the number of particles added on every rank.

    A piece of each rank at a time, until every rank has run out of particles to add.
    Each rank sends its particles to the ranks whose parts they reach, and adds those it receives to its own.
    The maps' units and kernels, the shell and the lightcone are agreed between the ranks, and an error on any rank is
    raised on all of them.

    :param  groups:             this rank's regions of each map, {name: list of SnapshotLightconeMap}
    :type   groups:             dict
    :param  pieces:             this rank's pieces of the shell
    :type   pieces:             iterable of swiftlet.snapshot_lightcone.LightconeOutput
    :param  ptype:              the particle type
    :type   ptype:              str
    :param  value_functions:    the value function of each map, {name: function}
    :type   value_functions:    dict
    :param  smooth:             If True, smooth the particles
    :type   smooth:             bool
    :param  allow_overlap:      see SnapshotLightconeMap.add
    :type   allow_overlap:      bool
    :param  chunk_size:         see SnapshotLightconeMap.add
    :type   chunk_size:         int
    :param  comm:               MPI communicator
    :type   comm:               mpi4py.MPI.Comm
    """
    from .mpi_support import exchange_particles

    names = sorted(groups)
    regions_of = comm.allgather({name: [_routing_geometry(r.geometry) for r in groups[name]] for name in names})
    if any(sorted(rank_regions) != names for rank_regions in regions_of):
        raise ValueError(f"every MPI rank must fill the same maps: {[sorted(r) for r in regions_of]}")
    totals = {name: [0, 0.0] for name in names}  # particles and sum of values of this rank's pieces
    iterator = iter(pieces)
    z_range, started, round_nr, error = None, False, 0, None
    while True:
        # this rank's next piece, checked, and its particles' values
        piece, coordinates, angular_hsml, values = None, np.zeros((0, 3)), np.zeros(0), {}
        try:
            if error is None:
                piece = next(iterator, None)
            if piece is not None:
                z_range, coordinates, hsml, values = _read_piece(
                    groups, piece, ptype, value_functions, smooth, allow_overlap, z_range if started else None
                )
                started = True

                if hasattr(coordinates, "units"):
                    coordinates = coordinates.to_value(unyt.Mpc).reshape(-1, 3)
                else:
                    coordinates = coordinates.reshape(-1, 3)

                angular_hsml = np.zeros(len(coordinates)) if hsml is None else hsml
        except Exception as raised:  # raised on every rank
            error = raised
        _raise_on_every_rank(comm, error)
        if comm.allreduce(int(piece is not None)) == 0:
            break

        if round_nr == 0:  # the shell and kernels of the ranks with pieces
            started_info = comm.allgather(
                (z_range, {name: groups[name][0].kernel.name if smooth and started else None for name in names})
            )
            ranges = {tuple(info[0]) for info in started_info if info[0] is not None}
            if len(ranges) > 1:
                raise ValueError(f"the ranks' pieces must be of one shell, not of redshifts {sorted(ranges)}")
            z_range = next((list(info[0]) for info in started_info if info[0] is not None), None)
            if smooth:
                _agree_kernels(groups, names, [info[1] for info in started_info])
        round_nr += 1

        # the maps' units: those already set, or of the first values on any rank
        candidates = comm.allgather(
            {
                name: str(groups[name][0].units or (_storable_units(values[name].units) if name in values else ""))
                for name in names
            }
        )
        for name in names:
            chosen = next((c[name] for c in candidates if c[name]), "")
            for region in groups[name]:
                region.units = region.units or (unyt.Unit(chosen) if chosen else None)

        # send each particle to every rank whose regions it reaches
        try:
            send_values = []
            for name in names:
                v = np.asarray(values[name].to_value(groups[name][0].units), dtype=float) if values else np.zeros(0)
                totals[name][0] += len(v)
                totals[name][1] += float(np.sum(v))
                send_values.append(v)
            search = {
                name: (groups[name][0]._projected.gamma * angular_hsml if smooth else np.zeros(len(coordinates)))
                for name in names
            }
            index, dest = [], []
            for rank, rank_regions in enumerate(regions_of):
                reach = np.zeros(len(coordinates), dtype=bool)
                for name in names:
                    for geometry in rank_regions[name]:
                        reach |= geometry.reaching(coordinates, search[name])
                index.append(np.flatnonzero(reach))
                dest.append(np.full(len(index[-1]), rank, dtype=np.int64))
            index, dest = np.concatenate(index), np.concatenate(dest)
            arrays = [coordinates[index], (angular_hsml if smooth else np.zeros(len(coordinates)))[index]]
            arrays += [v[index] for v in send_values]
        except Exception as raised:
            error = raised
        _raise_on_every_rank(comm, error)
        received = exchange_particles(dest, arrays, comm)

        try:  # the particles reaching this rank's regions
            if len(received[0]):
                _deposit_piece(
                    groups,
                    received[0],
                    received[1] if smooth else None,
                    dict(zip(names, received[2:])),
                    chunk_size,
                )
        except Exception as raised:  # raised on every rank at the next round
            error = raised

    if z_range is None:  # no rank had any pieces
        return 0
    # every rank's particles, and one lightcone for all
    totals = {name: [comm.allreduce(totals[name][0]), comm.allreduce(totals[name][1])] for name in names}
    rank_metadata = comm.allgather({name: groups[name][0].metadata for name in names})
    try:
        for name in names:
            for metadata in (m[name] for m in rank_metadata if m[name] is not None):
                for region in groups[name]:
                    region._check_lightcone(metadata)
    except Exception as raised:
        error = raised
    _raise_on_every_rank(comm, error)
    _record_shell(groups, ptype, z_range, totals, smooth)
    return int(totals[names[0]][0])


def _agree_kernels(groups, names, rank_kernels):
    """
    Give each map on this MPI rank the SPH kernel.

    :param  groups:         this rank's regions of each map, {name: list of SnapshotLightconeMap}
    :type   groups:         dict
    :param  names:          the maps' names
    :type   names:          list of str
    :param  rank_kernels:   the kernel name each rank found for each map (None without pieces)
    :type   rank_kernels:   list of dict
    """
    projected_of = {}  # tabulated once per kernel on this rank
    for name in names:
        found = {k[name] for k in rank_kernels if k[name] is not None}

        if len(found) > 1:
            raise ValueError(f"the map {name} is smoothed with different kernels on different ranks: {sorted(found)}")

        regions = groups[name]
        if regions[0]._projected is None:
            if not found:
                raise ValueError(f"no rank found the SPH kernel of the map {name}: give kernel=")
            kernel = found.pop()
            if kernel not in projected_of:
                projected_of[kernel] = ProjectedKernel(get_kernel(kernel))

            for region in regions:
                region.kernel, region._projected = projected_of[kernel].kernel, projected_of[kernel]

        projected_of.setdefault(regions[0].kernel.name, regions[0]._projected)


def _read_piece(groups, piece, ptype, value_functions, smooth, allow_overlap, z_range):
    """
    Check a piece of a shell, and return the shell's redshift range, the piece's coordinates, angular smoothing lengths
    (None without smoothing) and values for each map.

    :param  groups:             the regions of each map, {name: list of SnapshotLightconeMap}
    :type   groups:             dict
    :param  piece:              the piece
    :type   piece:              swiftlet.snapshot_lightcone.LightconeOutput
    :param  ptype:              the particle type
    :type   ptype:              str
    :param  value_functions:    the value function of each map, {name: function}
    :type   value_functions:    dict
    :param  smooth:             If True, the particles are smoothed
    :type   smooth:             bool
    :param  allow_overlap:      see SnapshotLightconeMap.add
    :type   allow_overlap:      bool
    :param  z_range:            the redshift range of the shell's first piece, or None for the first piece
    :type   z_range:            list of two floats
    """
    data, metadata = _piece_data(piece, ptype)
    if z_range is None:
        z_range = _start_pieces(groups, data, metadata, ptype, smooth, allow_overlap)
    else:
        _check_next_piece(groups, metadata, z_range)
    coordinates = data["Coordinates"]
    angular_hsml = get_angular_hsml(coordinates, data["SmoothingLengths"]) if smooth else None
    values = _values_of(groups, data, ptype, value_functions, len(coordinates))
    return z_range, coordinates, angular_hsml, values


def _piece_data(piece, ptype):
    """
    Returns a piece of the lightcones particle data (+ metadata) for one particle type.

    :param  piece:  the piece
    :type   piece:  swiftlet.snapshot_lightcone.LightconeOutput
    :param  ptype:  the particle type
    :type   ptype:  str
    """
    metadata = dict(getattr(piece, "metadata", None) or {})
    data = piece[ptype] if ptype in piece else piece
    return data, dict(getattr(data, "metadata", None) or metadata)


def _check_next_piece(groups, metadata, z_range):
    """
    Refuse a piece of another lightcone.

    :param  groups:     the regions of each map, {name: list of SnapshotLightconeMap}
    :type   groups:     dict
    :param  metadata:   the piece's metadata
    :type   metadata:   dict
    :param  z_range:    the first piece's redshift range
    :type   z_range:    list of two floats
    """
    if _redshift_range_of(metadata) != z_range:
        raise ValueError(
            f"the pieces must be of one shell: a piece of redshifts {_redshift_range_of(metadata)} after {z_range}"
        )
    for regions in groups.values():
        regions[0]._check_lightcone(metadata)


def _values_of(groups, data, ptype, value_functions, nr):
    """
    Returns the value each particle of a piece adds to each map, {name: unyt array}.

    :param  groups:             the regions of each map, {name: list of SnapshotLightconeMap}
    :type   groups:             dict
    :param  data:               the piece's particle data
    :type   data:               dict
    :param  ptype:              the particle type
    :type   ptype:              str
    :param  value_functions:    the value function of each map, {name: function}
    :type   value_functions:    dict
    :param  nr:                 number of particles of the piece
    :type   nr:                 int
    """
    values = {}
    for name in groups:
        value = value_functions[name](data, ptype)
        value = value if isinstance(value, unyt.unyt_array) else unyt.unyt_array(value, "dimensionless")
        if value.shape != (nr,):
            raise ValueError(f"value_function gave shape {value.shape}, not one value per particle ({nr},)")
        values[name] = value
    return values


def _deposit_piece(groups, coordinates, angular_hsml, values, chunk_size):
    """
    Add particles to the regions of each map that they reach, each particle's kernel summed once for a map's regions.

    :param  groups:         the regions of each map, {name: list of SnapshotLightconeMap}
    :type   groups:         dict
    :param  coordinates:    positions relative to the observer, shape (N, 3)
    :type   coordinates:    unyt.unyt_array or numpy.ndarray
    :param  angular_hsml:   angular smoothing lengths [radian], or None for no smoothing
    :type   angular_hsml:   numpy.ndarray
    :param  values:         the values of each map in its units, {name: numpy.ndarray}
    :type   values:         dict
    :param  chunk_size:     see SnapshotLightconeMap.add
    :type   chunk_size:     int
    """
    nr = len(coordinates)
    shared_sums = []  # (projected kernel, regions' pixels, kernel sums), for maps of the same regions
    for name, regions in groups.items():
        projected, search, sums = None, np.zeros(nr), None

        if angular_hsml is not None:
            projected = regions[0]._projected
            search = projected.gamma * angular_hsml
            pixels = [region.geometry for region in regions]
            sums = next((s for p, g, s in shared_sums if p is projected and g == pixels), None)
            if sums is None:
                sums = np.full(nr, -1.0)
                shared_sums.append((projected, pixels, sums))

        for region in regions:
            reach = np.flatnonzero(region.geometry.reaching(coordinates, search))
            if len(reach) == 0:
                continue
            if len(reach) == nr:  # all of them (e.g. a whole HEALPix map): no copies
                reach = slice(None)
            region_sums = None if sums is None else sums[reach]
            # a partial map gets the pixels the particles reach
            target = region.values
            if region.ipix is not None:
                target = PixelSums(region.ipix, region.values, region.geometry.pixel_range[0])
            region.geometry.deposit(
                target,
                coordinates[reach],
                values[name][reach],
                None if angular_hsml is None else angular_hsml[reach],
                projected,
                chunk_size,
                totals=region_sums,
            )
            if region.ipix is not None:
                region._set_pixel_sums(target)
            if sums is not None:
                sums[reach] = region_sums


def _record_shell(groups, ptype, z_range, totals, smooth):
    """
    Record the lightcone shell once on each region of each map.

    :param  groups:     the regions of each map, {name: list of SnapshotLightconeMap}
    :type   groups:     dict
    :param  ptype:      the particle type
    :type   ptype:      str
    :param  z_range:    the shell's redshift range
    :type   z_range:    list of two floats
    :param  totals:     number of particles and sum of values of each map, {name: [number, sum]}
    :type   totals:     dict
    :param  smooth:     If True, the particles were smoothed
    :type   smooth:     bool
    """
    # each region records the shell once, with all its particles and values
    for name, regions in groups.items():
        for region in regions:
            region.added.append(
                {
                    "particle_type": ptype,
                    "redshift_range": z_range,
                    "nr_particles": int(totals[name][0]),
                    "sum_of_values": float(totals[name][1]),
                    "smoothed": bool(smooth),
                }
            )

    return int(next(iter(totals.values()))[0])


@dataclass
class BeamWindow:
    """
    A window of a grid of beams offset from one another.

    This dataclass holds the window of the reference lattice that its map is made on (geometry, filled from this beam),
    and the square beam whose lightcone fills it.
    """

    geometry: "GnomonicGeometry"
    beam_vector: np.ndarray
    ang_side_length_deg: float
    square_rotation_deg: float

    def make_beam(self, simulation, **kwargs):
        r"""
        Returns the window's SnapshotSquareBeam.

        :param  simulation: the simulation
        :type   simulation: swiftlet.simulation_suites.Simulation
        :param  \*\*kwargs: the lightcone's other settings (e.g. orientation_lock), the same for every window
        :type   \*\*kwargs: dict
        """
        from .snapshot_lightcone import SnapshotSquareBeam

        return SnapshotSquareBeam(
            simulation,
            beam_vector=self.beam_vector,
            ang_side_length_deg=self.ang_side_length_deg,
            square_rotation_deg=self.square_rotation_deg,
            **kwargs,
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


def plan_beam_windows(beam_vector, nr_windows, window_npix, pixel_size_deg, margin_deg, square_rotation_deg=0.0):
    """
    Returns the pixels of a large map made of the maps of square beams offset from one another, and its windows
    (the whole map's GnomonicGeometry, list of BeamWindow in the order of GnomonicGeometry.regions).

    The map is a grid of nr_windows windows of window_npix pixels a side, centred on beam_vector. Each window is filled
    from a square beam pointed at its centre, reaching margin_deg beyond it.
    The maps join without seams (see SnapshotLightconeMap.join) if margin_deg is at least the largest search radius of
    the particles, and the beams share every other setting.

    :param  beam_vector:            the whole maps axis, which is set as the axis along the beam
    :type   beam_vector:            array-like, shape (3,)
    :param  nr_windows:             number of windows along x and y
    :type   nr_windows:             tuple
    :param  window_npix:            number of pixels along each side of a window
    :type   window_npix:            int
    :param  pixel_size_deg:         width [deg] of the pixels
    :type   pixel_size_deg:         float
    :param  margin_deg:             width [deg] each beam reaches beyond its window
    :type   margin_deg:             float
    :param  square_rotation_deg:    angle [deg] the map is turned about its axis
    :type   square_rotation_deg:    float
    """
    from .snapshot_lightcone import SnapshotSquareBeam

    nr_windows = tuple(int(n) for n in nr_windows)
    window_npix = int(window_npix)

    if min(nr_windows) < 1 or not 1 <= window_npix <= MAX_SIDE_NPIX:
        raise ValueError(
            f"nr_windows must be at least 1 and window_npix between 1 and {MAX_SIDE_NPIX}, not {nr_windows} and "
            f"{window_npix}"
        )

    if margin_deg < 0:
        raise ValueError(f"margin_deg must be at least 0, not {margin_deg}")

    axis = np.asarray(beam_vector, dtype=float).reshape(3)
    axis = axis / np.linalg.norm(axis)
    side_axes = SnapshotSquareBeam.side_axes_of(axis, square_rotation_deg)

    half = tuple(0.5 * n * window_npix * pixel_size_deg for n in nr_windows)

    whole = GnomonicGeometry(axis, half, pixel_size_deg, side_axes=side_axes)
    whole._set_window(tuple(-0.5 * n * window_npix for n in nr_windows), tuple(n * window_npix for n in nr_windows))

    windows = []
    u, v = whole.grid_side_axes
    for region in whole.regions(nr_regions=nr_windows):
        # the window's centre, and the directions of its corners
        xc, yc = 0.5 * (region.x_edges[0] + region.x_edges[-1]), 0.5 * (region.y_edges[0] + region.y_edges[-1])
        centre = np.tan(xc) * u + np.tan(yc) * v + axis
        centre /= np.linalg.norm(centre)

        # the beam's sides lined up with the grid's at its centre
        # + the grid's x axis moved onto the beam
        u_new, v_new = SnapshotSquareBeam.side_axes_of(centre, 0.0)
        u_moved = u - (u @ centre) * centre
        rotation = float(np.rad2deg(np.arctan2(u_moved @ v_new, u_moved @ u_new)))
        beam_u, beam_v = SnapshotSquareBeam.side_axes_of(centre, rotation)
        corners = [
            np.tan(x) * u + np.tan(y) * v + axis for x in region.x_edges[[0, -1]] for y in region.y_edges[[0, -1]]
        ]
        reach = max(
            max(abs(np.arctan2(c @ beam_u, c @ centre)), abs(np.arctan2(c @ beam_v, c @ centre))) for c in corners
        )
        side = 2.0 * (float(np.rad2deg(reach)) + float(margin_deg))

        geometry = region.with_beam(centre, ang_side_length_deg=side, square_rotation_deg=rotation)
        windows.append(BeamWindow(geometry, centre, side, rotation))

    return whole, windows
