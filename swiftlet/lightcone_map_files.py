#!/bin/env python
"""
Write lightcone maps to the files of lightcone redshift shells and read them back.

This module contains the tools to: write lightcone maps (lightcone_maps.SnapshotLightconeMap) to the files using the
same layout as FLAMINGO's HEALPix maps (readable with lightcone_io), read them back, and link a multiple files
containing either parts of a larger map or different maps of the same redshift shell with a virtual HDF5 file.

Each file of a shell holds its part (region) of every map, with the Units, InternalCodeUnits and Shell groups and
SWIFT's unit attributes::

    <basedir>/<basename>_shells/shell_<n>/<basename>.shell_<n>.<i>.hdf5      i = 0 to nr_files - 1

All-sky HEALPix maps are read by lightcone_io and :func:`~swiftlet.healpix_map_utils.sum_maps` too. Gnomonic maps
and partial HEALPix maps have no nside, so lightcone_io passes over them: read them with :func:`read_shell_map`.
For example::

    write_shell({"GasMass": gas_map, "StarMass": star_map}, "maps", "lightcone0", shell_nr=0, nr_files=4)
    gas = read_shell_map("maps", "lightcone0", 0, "GasMass")
    virtual = write_virtual_shell_file("maps", "lightcone0", 0)  # one file linking the four
    gas = SnapshotLightconeMap.read(virtual, "GasMass")


A single map within a redshift shell can be split across multiple files and linked with a virtual file.
All-sky HEALPix maps can be split across multiple files that each store equal numbers of pixel and are read by
lightcone_io.healpix_maps.ShellArray. Beam grids can be split across files by spatial regions of the larger map and
partial HEALPIx maps so that each file stores groups of pixels within a range of colatitudes, both map types can be read
with swiftlet's map reader tools.

Maps that are too large to hold in memory whole or require more particles than can be held in memory at once can be
written directly from the SnapshotLightcone one snapshotfile file at a time. ``write_shell_from_pieces`` fills and
writes maps from a lightcone particles as they are read from the snapshot files piece-by-piece
(by SnapshotLightcone.iter_file_pieces) so neither the particles nor maps are read in whole.

On MPI ranks (``comm=``), each rank writes its own part of each map as its own file of the shell, or with
``file_per="node"`` the ranks of each node write one file together.
"""

import copy
import os
import json
import numpy as np
import unyt

from .lightcone_maps import (
    BEAM_SETTING_NAMES,
    MAX_PIXEL_AREA_VARIATION,
    HealpixGeometry,
    SnapshotLightconeMap,
    _check_beams_joinable,
    _merge_added,
    _simulation_of,
    _region_slices,
    _warn,
    add_pieces,
    _rank_file,
    geometry_from_attributes,
    list_maps,
    _bounding_geometry,
    _raise_on_every_rank,
    _routing_geometry,
    _shared_kernel,
    make_empty_maps,
)

from .map_geometry import HealpixGeometry, _text, geometry_from_attributes, MapDistortionWarning, _warn_distortion


__all__ = [
    "write_shell",
    "write_shell_file",
    "write_shell_from_pieces",
    "read_shell_map",
    "write_virtual_shell_file",
    "write_joined_file",
    "shell_file_name",
    "shell_file_regions",
]


# the file of a shell holding one part (a region) of each of its maps, and the virtual file linking them
SHELL_FILE_FORMAT = "{basedir}/{basename}_shells/shell_{shell_nr}/{basename}.shell_{shell_nr}.{file_nr}.hdf5"
VIRTUAL_SHELL_FILE_FORMAT = "{basedir}/{basename}_shells/shell_{shell_nr}/{basename}.shell_{shell_nr}.virtual.hdf5"

# the units the shell files' Units and InternalCodeUnits groups give (SWIFT's names), in CGS: Mpc, Msun, s, K, A
SHELL_FILE_UNITS = {
    "Unit length in cgs (U_L)": float((1.0 * unyt.Mpc).to_value("cm")),
    "Unit mass in cgs (U_M)": float((1.0 * unyt.Msun).to_value("g")),
    "Unit time in cgs (U_t)": 1.0,
    "Unit temperature in cgs (U_T)": 1.0,
    "Unit current in cgs (U_I)": 1.0,
}


def shell_file_name(basedir, basename, shell_nr, file_nr):
    """
    Returns the path of a file for a lightcone shell's maps.

    Uses the same naming conventions as lightcone_io.

    :param  basedir:    directory of the lightcone's map files
    :type   basedir:    str
    :param  basename:   name of the lightcone, e.g. "lightcone0"
    :type   basename:   str
    :param  shell_nr:   number of the shell
    :type   shell_nr:   int
    :param  file_nr:    number of the file
    :type   file_nr:    int
    """
    return SHELL_FILE_FORMAT.format(basedir=basedir, basename=basename, shell_nr=int(shell_nr), file_nr=int(file_nr))


def shell_file_regions(geometry, nr_files=None):
    """
    Returns the part of a map each file of a shell holds, in file order.

    A HEALPix map's files hold equal ranges of its pixels (the last fewer), as lightcone_io reads them: file k pixels
    k n to (k + 1) n - 1, where n is the number of pixels of the first file.

    A gnomonic map's files hold its regions (or sub sections; see GnomonicGeometry.tiles): nr_files along x and y, or
    along x if one number.

    :param  geometry:   the whole map's pixels
    :type   geometry:   HealpixGeometry or GnomonicGeometry
    :param  nr_files:   number of files, of a gnomonic map along x and y (or x). If None, one for HEALPix, the fewest
                        regions of at most MAX_SIDE_NPIX pixels a side for a gnomonic map
    :type   nr_files:   int or tuple
    """
    if not isinstance(geometry, HealpixGeometry):
        if nr_files is None:
            return geometry.regions()
        nr_files = (int(nr_files), 1) if np.ndim(nr_files) == 0 else tuple(int(n) for n in nr_files)
        return geometry.regions(nr_regions=nr_files)
    nr_files = 1 if nr_files is None else int(nr_files)
    if nr_files < 1:
        raise ValueError(f"nr_files must be at least 1, not {nr_files}")
    if geometry.is_partial:
        return [
            HealpixGeometry(geometry.nside, geometry.nest, ipix=part)
            for part in np.array_split(geometry.ipix, nr_files)
        ]
    first, end = geometry.pixel_range
    per_file = -(-(end - first) // nr_files)
    if (nr_files - 1) * per_file >= end - first:
        raise ValueError(f"{nr_files} files of {per_file} pixels leave some of the {end - first} pixels' files empty")
    return [
        HealpixGeometry(geometry.nside, geometry.nest, (first + k * per_file, min(first + (k + 1) * per_file, end)))
        for k in range(nr_files)
    ]


def _file_regions(dataset, whole):
    """
    Returns the regions of a map in the files of its shell, from its dataset's file_layout attribute.

    :param  dataset:    the map's dataset in one file of the shell
    :type   dataset:    h5py.Dataset
    :param  whole:      the whole map's pixels
    :type   whole:      HealpixGeometry or GnomonicGeometry
    """
    layout = tuple(int(n) for n in np.ravel(dataset.attrs["file_layout"]))
    return shell_file_regions(whole, layout if len(layout) == 2 else layout[0])


def _copy_shell_groups(infile, outfile):
    """
    Copy a shell file's Units, InternalCodeUnits and Shell groups to another file.

    :param  infile:     the shell file
    :type   infile:     h5py.File
    :param  outfile:    the other file
    :type   outfile:    h5py.File
    """
    for group in ("Units", "InternalCodeUnits", "Shell"):
        if group in infile:
            infile.copy(group, outfile)


def _unit_attributes(units):
    """
    Returns the unit attributes (CGS conversion factor and the exponents of each base unit) of a map's dataset.

    SWIFT's units have no angles and are written as dimensionless radians. the map's own units are kept in its
    units attribute.

    :param  units:  the map's units
    :type   units:  str or unyt.unit_object.Unit
    """
    units = unyt.Unit(units)
    cgs_factor = float(units.get_conversion_factor(units.get_cgs_equivalent())[0])
    # a dimensionless map (e.g. Compton y, a count) has every exponent 0 (sympy gives its dimensions as {1: 1}), and
    # angles none (unyt's CGS equivalent is in radians)
    ignored = (unyt.dimensions.dimensionless, unyt.dimensions.angle)
    powers = {d: p for d, p in units.dimensions.as_powers_dict().items() if d not in ignored}
    exponents = {
        "U_I": unyt.dimensions.current_mks,
        "U_L": unyt.dimensions.length,
        "U_M": unyt.dimensions.mass,
        "U_T": unyt.dimensions.temperature,
        "U_t": unyt.dimensions.time,
    }
    known = set(exponents.values()) | {unyt.dimensions.current_cgs}
    if any(dimension not in known for dimension in powers):
        raise ValueError(f"the units {units} can't be written as powers of SWIFT's base units")
    attrs = {f"{name} exponent": [float(powers.get(dimension, 0))] for name, dimension in exponents.items()}
    attrs["Conversion factor to CGS (not including cosmological corrections)"] = [cgs_factor]
    attrs["Conversion factor to physical CGS (including cosmological corrections)"] = [cgs_factor]
    attrs["a-scale exponent"] = [0.0]
    attrs["h-scale exponent"] = [0.0]
    attrs["Expression for physical CGS units"] = str(units.get_cgs_equivalent())
    return attrs


def _write_shell_groups(outfile, nr_files, radii, z_range, filename):
    """
    Write (or check) the groups of a file that lightcone_io reads.

    The essentiaL groups: Units,  InternalCodeUnits and Shell (the number
    of files, comoving radii and redshift range of the shell).

    :param  outfile:    the open file
    :type   outfile:    h5py.File
    :param  nr_files:   number of files of the shell
    :type   nr_files:   int
    :param  radii:      inner and outer comoving radius [Mpc] of the shell
    :type   radii:      sequence of two floats
    :param  z_range:    redshift range of the shell, or None
    :type   z_range:    sequence of two floats
    :param  filename:   the file's path, for errors
    :type   filename:   str
    """
    for group in ("Units", "InternalCodeUnits"):
        if group not in outfile:
            for attr, value in SHELL_FILE_UNITS.items():
                outfile.require_group(group).attrs[attr] = [value]
    if "Shell" in outfile:
        shell = outfile["Shell"].attrs
        written = (int(np.ravel(shell["nr_files_per_shell"])[0]), float(np.ravel(shell["comoving_inner_radius"])[0]))
        if written[0] != int(nr_files) or not np.isclose(written[1], radii[0], rtol=1e-9):
            raise ValueError(
                f"{filename} is a file of another shell: {written[0]} files and inner radius {written[1]} Mpc, not "
                f"{nr_files} and {radii[0]}"
            )
        return
    shell = outfile.create_group("Shell").attrs
    shell["nr_files_per_shell"] = [int(nr_files)]
    shell["comoving_inner_radius"] = [float(radii[0])]  # in the Units group's length unit, Mpc
    shell["comoving_outer_radius"] = [float(radii[1])]
    if z_range is not None:
        shell["redshift_range"] = np.array(z_range, dtype=float)


def write_shell_file(
    lightcone_map,
    basedir,
    basename,
    shell_nr,
    file_nr,
    nr_files,
    name,
    map_geometry=None,
    comoving_radii=None,
    overwrite=False,
    compression="gzip",
):
    """
    Write a map, or a region of one, to one file of a lightcone redshift shell.

    Use the same naming conventions and file structure as lightcone_io:
    ``<basedir>/<basename>_shells/shell_<shell_nr>/<basename>.shell_<shell_nr>.<file_nr>.hdf5``.

    Each file for a given lightcone redshift shell holds its part of every map. Note this functions doesn't remove
    existing maps of different quantities, they are kept in the file, but maps with the same name will be overwritten.

    :param  lightcone_map:  the map, or a region of a map (see SnapshotLightconeMap.part, shell_file_regions)
    :type   lightcone_map:  swiftlet.lightcone_maps.SnapshotLightconeMap
    :param  basedir:        directory of the lightcone's map files
    :type   basedir:        str
    :param  basename:       name of the lightcone, e.g. "lightcone0"
    :type   basename:       str
    :param  shell_nr:       number of the shell
    :type   shell_nr:       int
    :param  file_nr:        number of the file (the number given to the region of the map it holds)
    :type   file_nr:        int
    :param  nr_files:       number total number of files that the maps for a given lightcone's shell are split over
    :type   nr_files:       int or tuple
    :param  name:           name of the map, e.g. "GasMass"
    :type   name:           str
    :param  map_geometry:   the geometry of the whole map's pixels, of which this map is a smaller region, is indicated
                            by file_nr. If None, the geometry is for this map, meaning this map is the whole map
                            (i.e. the map was written whole, nr_files must be 1)
    :type   map_geometry:   HealpixGeometry or GnomonicGeometry
    :param  comoving_radii: inner and outer comoving radius [Mpc] of lightcone shown in this map. If
                            None, from the redshift range of the particles added and the simulation's cosmology
    :type   comoving_radii: sequence of two floats
    :param  overwrite:      If True, replace a map of that name
    :type   overwrite:      bool
    :param  compression:    HDF5 compression of the dataset (e.g. "gzip"), or None
    :type   compression:    str
    """
    import h5py

    whole = lightcone_map.geometry if map_geometry is None else map_geometry

    if lightcone_map.ipix is not None:  # a partial map: any of its pixels in each file, in order (e.g. a rank's)
        expected = [lightcone_map.geometry] * (1 if nr_files is None else int(nr_files))
    else:
        expected = shell_file_regions(whole, nr_files)

    # the files along each side, as written in the attributes: (number,) for a HEALPix map, (along x, along y) for a
    # gnomonic map
    if isinstance(whole, HealpixGeometry):
        layout = (len(expected),)
    else:
        layout = (len({t.first_pixel[0] for t in expected}), len({t.first_pixel[1] for t in expected}))

    if not 0 <= int(file_nr) < len(expected):
        raise ValueError(f"file_nr must be between 0 and {len(expected) - 1}, not {file_nr}")

    if lightcone_map.ipix is None and lightcone_map.geometry != expected[int(file_nr)]:
        raise ValueError(
            f"file {file_nr} of {nr_files} holds the region {expected[int(file_nr)]!r} of the map (see "
            f"shell_file_regions), not {lightcone_map.geometry!r}"
        )
    z_range = lightcone_map.redshift_range
    radii = _comoving_radii(lightcone_map, z_range) if comoving_radii is None else [float(r) for r in comoving_radii]

    filename = shell_file_name(basedir, basename, shell_nr, file_nr)
    os.makedirs(os.path.dirname(filename), exist_ok=True)

    with h5py.File(filename, "a") as outfile:
        _write_shell_groups(outfile, len(expected), radii, z_range, filename)
        if name in outfile:
            if not overwrite:
                raise FileExistsError(f"{filename} already has a map {name}: give overwrite=True to replace it")
            del outfile[name]

        dataset = lightcone_map._write_values(outfile, name, compression)  # a partial map's group
        for attr, value in _unit_attributes(lightcone_map.units or "dimensionless").items():
            dataset.attrs[attr] = value
        # the whole map's pixels (a partial map's: this file's)
        dataset.attrs["number_of_pixels"] = [
            int((lightcone_map.geometry if lightcone_map.ipix is not None else whole).nr_pixels)
        ]
        dataset.attrs["file_layout"] = np.array(layout)  # the files along each side (see shell_file_regions)

        if isinstance(whole, HealpixGeometry):
            if not whole.is_partial:
                dataset.attrs["nside"] = [int(whole.nside)]  # as lightcone_io reads a HEALPix map
        else:
            dataset.attrs["map_first_pixel"] = np.array(whole.first_pixel)
            dataset.attrs["map_shape"] = np.array(whole.shape)


def write_shell_from_pieces(
    make_pieces,
    geometry,
    ptype,
    value_functions,
    basedir,
    basename,
    shell_nr,
    nr_files=None,
    files_per_pass=None,
    kernel=None,
    simulation=None,
    units=None,
    smooth=True,
    comoving_radii=None,
    overwrite=False,
    compression="gzip",
    chunk_size=None,
    make_all_sky=True,
    comm=None,
    file_per="rank",
):
    """
    Fill the maps of one shell from its particles, given piece by piece, and write them to the shell's files.

    The regions of files_per_pass files are filled together in one pass over the pieces, then written and dropped, so a
    map of any size can be made. Each pass calls make_pieces again. Partial HEALPix maps are filled in one pass.
    With MPI, each MPI rank fills and writes its own files as either one file per pass (where nr_files is a multiple of
    the number of ranks) or one file per node (with file_per="node") where the ranks of each node fill one file in one
    pass. Returns the number of particles added::

        def pieces():
            properties = ["Masses", "SmoothingLengths"]
            return shell_pieces(beam, (0.1, 0.2), "PartType0", properties, max_particles_per_read=10**7)

        # a 10 deg beam in pixels of 0.0005 deg: 20000 pixels a side, in four files of 10000
        geometry = GnomonicGeometry.from_metadata(beam.lightcone_metadata(), 0.0005)
        functions = {"GasMass": gas_mass}
        nr = write_shell_from_pieces(
            pieces, geometry, "PartType0", functions, "maps", "lc0", 3, nr_files=(2, 2), files_per_pass=2
        )

    :param  make_pieces:        function returning the pieces of the shell, called once per pass
    :type   make_pieces:        callable
    :param  geometry:           the whole maps' pixels, the same for every map
    :type   geometry:           HealpixGeometry or GnomonicGeometry
    :param  ptype:              the particle type
    :type   ptype:              str
    :param  value_functions:    function giving the value each particle adds to each map, {name: function}, see
                                SnapshotLightconeMap.add
    :type   value_functions:    dict
    :param  basedir:            directory of the lightcone's map files
    :type   basedir:            str
    :param  basename:           name of the lightcone, e.g. "lightcone0"
    :type   basename:           str
    :param  shell_nr:           number of the shell
    :type   shell_nr:           int
    :param  nr_files:           number of files to split the maps between.
    :type   nr_files:           int or tuple
    :param  files_per_pass:     the number of files whose sub-regions are filled together. If None, all of them are
                                written at once, in one pass
    :type   files_per_pass:     int
    :param  kernel:             the SPH kernel (see SnapshotLightconeMap), if None, use the simulation suites.
    :type   kernel:             str or SPHKernel or swiftlet.sph_kernels.ProjectedKernel
    :param  simulation:         the Simulation
    :type   simulation:         swiftlet.simulation_suites.Simulation
    :param  units:              units of the maps
    :type   units:              str or unyt.unit_object.Unit
    :param  smooth:             If True, smooth the particles with the SPH kernel
    :type   smooth:             bool
    :param  comoving_radii:     inner and outer comoving radius [Mpc] of the lightcone included in the map
    :type   comoving_radii:     sequence of two floats
    :param  overwrite:          If True, replace maps of those names already in the files
    :type   overwrite:          bool
    :param  compression:        HDF5 compression of the datasets (e.g. "gzip"), or None
    :type   compression:        str
    :param  chunk_size:         see SnapshotLightconeMap.add
    :type   chunk_size:         int
    :param  make_all_sky:       If False, partial HEALPix maps of geometry's nside and ordering
    :type   make_all_sky:       bool
    :param  comm:               MPI communicator, called by every rank. If None, serial
    :type   comm:               mpi4py.MPI.Comm
    :param  file_per:           with comm, "rank" (the default: files of each rank) or "node" (one file per node)
    :type   file_per:           str
    """
    kernel = _shared_kernel(kernel)

    if comm is not None:
        return _write_shell_from_pieces_on_ranks(
            make_pieces,
            geometry,
            ptype,
            value_functions,
            (basedir, basename, shell_nr),
            nr_files,
            files_per_pass,
            dict(kernel=kernel, simulation=simulation, units=units),
            dict(smooth=smooth, chunk_size=chunk_size),
            dict(comoving_radii=comoving_radii, overwrite=overwrite, compression=compression),
            make_all_sky,
            comm,
            file_per,
        )
    if not make_all_sky or getattr(geometry, "is_partial", False):
        if files_per_pass is not None:
            raise TypeError("partial maps are filled whole, in one pass: give no files_per_pass")
        maps = {
            name: SnapshotLightconeMap(
                geometry=geometry, kernel=kernel, simulation=simulation, units=units, make_all_sky=False
            )
            for name in value_functions
        }
        nr_added = add_pieces(maps, make_pieces(), ptype, value_functions, smooth=smooth, chunk_size=chunk_size)
        write_shell(maps, basedir, basename, shell_nr, nr_files, comoving_radii, overwrite, compression)
        return nr_added

    regions = shell_file_regions(geometry, nr_files)
    files_per_pass = len(regions) if files_per_pass is None else int(files_per_pass)

    if files_per_pass < 1:
        raise ValueError(f"files_per_pass must be at least 1, not {files_per_pass}")

    nr_added = 0
    for start in range(0, len(regions), files_per_pass):  # each pass reads every particle of the shell
        file_nrs = range(start, min(start + files_per_pass, len(regions)))
        maps = {
            name: [
                SnapshotLightconeMap(geometry=regions[k], kernel=kernel, simulation=simulation, units=units)
                for k in file_nrs
            ]
            for name in value_functions
        }

        nr_added = add_pieces(maps, make_pieces(), ptype, value_functions, smooth=smooth, chunk_size=chunk_size)

        for name, region_maps in maps.items():
            for file_nr, region_map in zip(file_nrs, region_maps):
                write_shell_file(
                    region_map,
                    basedir,
                    basename,
                    shell_nr,
                    file_nr,
                    nr_files,
                    name,
                    map_geometry=geometry,
                    comoving_radii=comoving_radii,
                    overwrite=overwrite,
                    compression=compression,
                )

    return nr_added


def _write_shell_from_pieces_on_ranks(
    make_pieces,
    geometry,
    ptype,
    value_functions,
    shell,
    nr_files,
    files_per_pass,
    map_settings,
    fill_settings,
    write_settings,
    make_all_sky,
    comm,
    file_per,
):
    """
    write_shell_from_pieces on MPI ranks, and return the number of particles added on every rank.

    :param  make_pieces:        function returning this rank's pieces, called once per pass
    :type   make_pieces:        callable
    :param  geometry:           the whole maps' pixels
    :type   geometry:           HealpixGeometry or GnomonicGeometry
    :param  ptype:              the particle type
    :type   ptype:              str
    :param  value_functions:    the value function of each map, {name: function}
    :type   value_functions:    dict
    :param  shell:              (basedir, basename, shell_nr)
    :type   shell:              tuple
    :param  nr_files:           number of files, a multiple of the number of ranks. If None, the number of ranks
    :type   nr_files:           int or tuple of two ints
    :param  files_per_pass:     must be None
    :type   files_per_pass:     int
    :param  map_settings:       kernel, simulation and units of the maps
    :type   map_settings:       dict
    :param  fill_settings:      smooth and chunk_size
    :type   fill_settings:      dict
    :param  write_settings:     comoving_radii, overwrite and compression
    :type   write_settings:     dict
    :param  make_all_sky:       If False, partial HEALPix maps
    :type   make_all_sky:       bool
    :param  comm:               MPI communicator
    :type   comm:               mpi4py.MPI.Comm
    :param  file_per:           "rank" or "node"
    :type   file_per:           str
    """
    size, rank = comm.Get_size(), comm.Get_rank()
    if files_per_pass is not None:
        raise TypeError("on MPI ranks each rank fills one file per pass: give no files_per_pass")

    partial = not make_all_sky or getattr(geometry, "is_partial", False)
    if partial or file_per == "node":
        # one pass: each rank's part of its own file, or its share of its node's file
        nr_rank_files = _rank_file(comm, file_per)[1]
        if nr_files is not None and int(np.prod(nr_files)) != nr_rank_files:
            raise ValueError(
                f"{'partial maps are' if partial else 'with file_per=node, maps are'} written one file per "
                f"{file_per}: {nr_rank_files} files, not {nr_files}"
            )

        maps = make_empty_maps(
            geometry, list(value_functions), make_all_sky=make_all_sky, comm=comm, file_per=file_per, **map_settings
        )

        nr_added = add_pieces(maps, make_pieces(), ptype, value_functions, comm=comm, **fill_settings)
        write_shell(maps, *shell, comm=comm, file_per=file_per, **write_settings)
        return nr_added

    if nr_files is None:
        nr_files = size if isinstance(geometry, HealpixGeometry) else (size, 1)

    regions = shell_file_regions(geometry, nr_files)
    if len(regions) % size:
        raise ValueError(f"on MPI ranks nr_files must be a multiple of the {size} ranks, not {nr_files}")

    nr_added = 0
    for start in range(0, len(regions), size):
        file_nr = start + rank
        maps = {name: SnapshotLightconeMap(geometry=regions[file_nr], **map_settings) for name in value_functions}
        nr_added = add_pieces(maps, make_pieces(), ptype, value_functions, comm=comm, **fill_settings)
        for name in sorted(maps):
            error = None
            try:
                write_shell_file(maps[name], *shell, file_nr, nr_files, name, map_geometry=geometry, **write_settings)
            except Exception as raised:  # raised on every rank
                error = raised
            _raise_on_every_rank(comm, error)
    return nr_added


def _comoving_radii(lightcone_map, z_range):
    """
    Returns the comoving radii [Mpc] of a redshift range, with the cosmology of a map's simulation.

    :param  lightcone_map:  the map
    :type   lightcone_map:  swiftlet.lightcone_maps.SnapshotLightconeMap
    :param  z_range:        the redshift range
    :type   z_range:        sequence of two floats
    """
    from .snapshot_cosmology import SnapshotCosmology

    simulation = _simulation_of(lightcone_map.simulation, lightcone_map.metadata)
    if z_range is None or simulation is None:
        raise ValueError(
            "the shell's comoving radii need the redshift range of the particles added and the simulation (its "
            "cosmology): give comoving_radii"
        )
    try:
        cosmology = SnapshotCosmology.from_simulation(simulation)
    except (OSError, ValueError, KeyError) as error:  # KeyError: a snapshot without a Cosmology group
        raise ValueError(
            f"the shell's comoving radii need the cosmology of {simulation.box_res}/{simulation.name}, which can't "
            f"be read ({error}): give comoving_radii"
        ) from error
    return [float(r) for r in cosmology.comoving_distance(z_range).value]


def write_shell(
    maps,
    basedir,
    basename,
    shell_nr,
    nr_files=None,
    comoving_radii=None,
    overwrite=False,
    compression="gzip",
    comm=None,
    file_per="rank",
):
    """
    Write the maps of a lightcone redshift shell to its files, with each file holding its part of every map.

    The files are written with this format:
    ``<basedir>/<basename>_shells/shell_<shell_nr>/<basename>.shell_<shell_nr>.<i>.hdf5``, and each map
    keeps its own attributes. The files can be linked together with a virtual file, see write_virtual_shell_file.


    :param  maps:           the shell's maps, {name: map}
    :type   maps:           dict
    :param  basedir:        directory of the lightcone's map files
    :type   basedir:        str
    :param  basename:       name of the lightcone, e.g. "lightcone0"
    :type   basename:       str
    :param  shell_nr:       number of the shell
    :type   shell_nr:       int
    :param  nr_files:       number of files to split each map between (see shell_file_regions)
    :type   nr_files:       int or tuple
    :param  comoving_radii: inner and outer comoving radius [Mpc] of the lightcone included in the map. If None, it is
                            taken from the maps.
    :type   comoving_radii: sequence of two floats
    :param  overwrite:      If True, replace maps of those names already in the files
    :type   overwrite:      bool
    :param  compression:    HDF5 compression of the datasets (e.g. "gzip"), or None
    :type   compression:    str
    :param  comm:           MPI communicator. Each rank writes its own part of each map (see make_empty_maps) as its
                            file, with no nr_files. If None, serial
    :type   comm:           mpi4py.MPI.Comm
    :param  file_per:       with comm, "rank" (each rank's own file) or "node": the ranks of each node send their
                            shares to its first rank, which holds the node's part of each map while writing it. As
                            the maps were made (see make_empty_maps)
    :type   file_per:       str
    """
    if comm is not None:  # make maps split over multiple MPI ranks
        if nr_files is not None:
            raise TypeError("on MPI ranks each rank (or node) writes its own part as one file: give no nr_files")
        file_nr, nr_rank_files, file_comm = _rank_file(comm, file_per)
        for name in sorted(maps):
            lightcone_map, error, file_map = maps[name], None, None

            # the whole map's pixels, from every rank's part (a partial map's parts are its files' pixels)
            parts = comm.allgather(_routing_geometry(lightcone_map.geometry))

            try:
                file_map = _file_map(lightcone_map, file_comm)
            except Exception as raised:  # raised on every rank
                error = raised

            try:
                if file_map is None:
                    pass  # another rank of the node writes its file
                elif lightcone_map.ipix is not None:
                    whole, nr = None, nr_rank_files
                elif isinstance(parts[0], HealpixGeometry):
                    whole, nr = HealpixGeometry(parts[0].nside, parts[0].nest), nr_rank_files
                else:
                    whole, nr = _bounding_geometry(parts), (nr_rank_files, 1)
                if file_map is not None:
                    write_shell_file(
                        file_map,
                        basedir,
                        basename,
                        shell_nr,
                        file_nr,
                        nr,
                        name,
                        map_geometry=whole,
                        comoving_radii=comoving_radii,
                        overwrite=overwrite,
                        compression=compression,
                    )
            except Exception as raised:  # raised on every rank
                error = error or raised
            _raise_on_every_rank(comm, error)
        return
    for name, lightcone_map in maps.items():  # make maps in serial
        for file_nr, region in enumerate(shell_file_regions(lightcone_map.geometry, nr_files)):
            write_shell_file(
                lightcone_map.part(region),
                basedir,
                basename,
                shell_nr,
                file_nr,
                nr_files,
                name,
                map_geometry=lightcone_map.geometry,
                comoving_radii=comoving_radii,
                overwrite=overwrite,
                compression=compression,
            )


def _file_map(lightcone_map, file_comm):
    """
    Returns the part of a map in a file shared by several ranks, put together from their shares on the file's first
    rank (None on the others), or the map itself if the rank writes its own file.

    Called by every rank of the file. The shares are sent one after another, so the first rank holds the file's part
    of the map besides its own share.

    :param  lightcone_map:  this rank's share of the map
    :type   lightcone_map:  swiftlet.lightcone_maps.SnapshotLightconeMap
    :param  file_comm:      the ranks sharing the file, in order, or None for a rank's own file
    :type   file_comm:      mpi4py.MPI.Comm
    """
    from .mpi_support import receive_array, send_array

    if file_comm is None or file_comm.Get_size() == 1:
        return lightcone_map

    geometries = file_comm.gather(_routing_geometry(lightcone_map.geometry), root=0)
    partial = lightcone_map.ipix is not None

    if file_comm.Get_rank() != 0:
        if partial:
            send_array(lightcone_map.ipix, 0, file_comm)
        send_array(lightcone_map.values, 0, file_comm)
        return None

    ipix, values = [lightcone_map.ipix], [lightcone_map.values]
    for source in range(1, file_comm.Get_size()):
        if partial:
            ipix.append(receive_array(source, file_comm))
        values.append(receive_array(source, file_comm))

    first = geometries[0]
    if isinstance(first, HealpixGeometry):  # consecutive ranges of pixels
        pixel_range = (first.pixel_range[0], geometries[-1].pixel_range[1])
        geometry = HealpixGeometry(first.nside, first.nest, pixel_range, ipix=np.concatenate(ipix) if partial else None)
    else:  # consecutive bands of columns
        geometry = _bounding_geometry(geometries)

    return lightcone_map._with_pixels(geometry, np.concatenate(values))


def _whole_geometry(dataset):
    """
    Returns the pixels for the whole map and the pixels of a maps sub-region held in a hdf5 files dataset.

    :param  dataset:    the dataset of the map in one file of the shell
    :type   dataset:    h5py.Dataset
    """
    region = geometry_from_attributes(dataset.attrs)
    if isinstance(region, HealpixGeometry):
        return HealpixGeometry(region.nside, region.nest), region
    whole = copy.copy(region)
    whole._set_window(tuple(dataset.attrs["map_first_pixel"]), tuple(int(n) for n in dataset.attrs["map_shape"]))
    return whole, region


def _overlap(region, window):
    """
    Returns the indices of the overlap of a region and a window of the same lattice in each, or None.

    :param  region:   a sub-region of a map
    :type   region:   HealpixGeometry or GnomonicGeometry
    :param  window: another part of the map
    :type   window: HealpixGeometry or GnomonicGeometry
    """
    if isinstance(region, HealpixGeometry):
        lo, hi = max(region.pixel_range[0], window.pixel_range[0]), min(region.pixel_range[1], window.pixel_range[1])
        if hi <= lo:
            return None
        return slice(lo - region.pixel_range[0], hi - region.pixel_range[0]), slice(
            lo - window.pixel_range[0], hi - window.pixel_range[0]
        )
    in_region, in_window = [], []
    for k in (0, 1):
        lo = max(region.first_pixel[k], window.first_pixel[k])
        hi = min(region.first_pixel[k] + region.shape[k], window.first_pixel[k] + window.shape[k])
        if hi <= lo:
            return None
        in_region.append(slice(int(lo - region.first_pixel[k]), int(hi - region.first_pixel[k])))
        in_window.append(slice(int(lo - window.first_pixel[k]), int(hi - window.first_pixel[k])))
    return tuple(in_region), tuple(in_window)


def read_shell_map(basedir, basename, shell_nr, name, window=None, simulation=None):
    """
    Returns a map of a lightcone shell written by write_shell (or write_shell_file), the whole map or a window of it,
    read from the files holding its pixels only.

    :param  basedir:    directory of the lightcone's map files
    :type   basedir:    str
    :param  basename:   name of the lightcone, e.g. "lightcone0"
    :type   basename:   str
    :param  shell_nr:   number of the shell
    :type   shell_nr:   int
    :param  name:       name of the map, e.g. "GasMass"
    :type   name:       str
    :param  window:     a window of a gnomonic map's lattice, or a range of an all-sky HEALPix map's pixels. If None,
                        the whole map (a partial map is always read whole)
    :type   window:     GnomonicGeometry or HealpixGeometry
    :param  simulation: the Simulation, to read its SPH kernel from if the map doesn't store it as an attribute
    :type   simulation: swiftlet.simulation_suites.Simulation
    """
    import h5py

    first_file = shell_file_name(basedir, basename, shell_nr, 0)
    with h5py.File(first_file, "r") as infile:
        if name not in infile:
            raise KeyError(f"no map {name} in {first_file}: it has {list_maps(first_file)}")
        nr_files = int(np.ravel(infile["Shell"].attrs["nr_files_per_shell"])[0])

        if isinstance(infile[name], h5py.Group):
            if window is not None:
                raise TypeError("a partial HEALPix map is read whole: give no window")
            return _read_partial_shell_map(basedir, basename, shell_nr, name, nr_files, simulation)

        whole, _ = _whole_geometry(infile[name])
        window = whole if window is None else window
        window.offset_in(whole)  # inside the map, of its lattice

        lightcone_map = SnapshotLightconeMap._empty_like_dataset(infile[name], window, simulation)

    for file_nr in range(nr_files):
        with h5py.File(shell_file_name(basedir, basename, shell_nr, file_nr), "r") as infile:
            dataset = infile[name]
            overlap = _overlap(geometry_from_attributes(dataset.attrs), window)
            if overlap is not None:
                lightcone_map.values[overlap[1]] = dataset[overlap[0]]

    return lightcone_map


def _read_partial_shell_map(basedir, basename, shell_nr, name, nr_files, simulation=None):
    """
    Returns a partial HEALPix map of a lightcone shell, its pixels (ipix) and values read from each of its files.

    :param  basedir:    directory of the lightcone's map files
    :type   basedir:    str
    :param  basename:   name of the lightcone
    :type   basename:   str
    :param  shell_nr:   number of the shell
    :type   shell_nr:   int
    :param  name:       name of the map
    :type   name:       str
    :param  nr_files:   number of files of the shell
    :type   nr_files:   int
    :param  simulation: the simulation, to read its SPH kernel from if the map has none yet
    :type   simulation: swiftlet.simulation_suites.Simulation
    """
    import h5py

    ipix, values = [], []
    for file_nr in range(nr_files):
        with h5py.File(shell_file_name(basedir, basename, shell_nr, file_nr), "r") as infile:
            ipix.append(infile[name]["ipix"][...])
            values.append(infile[name]["values"][...])
    with h5py.File(shell_file_name(basedir, basename, shell_nr, 0), "r") as infile:
        group = infile[name]
        part = geometry_from_attributes(group.attrs, group["ipix"])
        geometry = HealpixGeometry(part.nside, part.nest, ipix=np.concatenate(ipix))
        lightcone_map = SnapshotLightconeMap._empty_like_dataset(group, geometry, simulation)
    lightcone_map.values[:] = np.concatenate(values)
    return lightcone_map


def _link_partial_map(outfile, first, name, filenames):
    """
    Write a partial HEALPix map's group to a virtual file.

    The group contains the partial maps ipix and values.

    :param  outfile:    the virtual file
    :type   outfile:    h5py.File
    :param  first:      the map's group in the shell's first file
    :type   first:      h5py.Group
    :param  name:       name of the map
    :type   name:       str
    :param  filenames:  the shell's files, in order
    :type   filenames:  list of str
    """
    import h5py

    lengths = []
    for filename in filenames:
        with h5py.File(filename, "r") as part:
            lengths.append(len(part[name]["ipix"]))
    group = outfile.create_group(name)
    for dataset_name in ("ipix", "values"):
        dtype = first[dataset_name].dtype
        layout = h5py.VirtualLayout(shape=(sum(lengths),), dtype=dtype)
        start = 0
        for filename, length in zip(filenames, lengths):
            source = h5py.VirtualSource(
                os.path.basename(filename), f"{name}/{dataset_name}", shape=(length,), dtype=dtype
            )
            layout[start : start + length] = source
            start += length
        dataset = group.create_virtual_dataset(dataset_name, layout)
        for attr, value in first[dataset_name].attrs.items():
            dataset.attrs[attr] = value
    for attr, value in first.attrs.items():
        group.attrs[attr] = value
    group.attrs["number_of_pixels"] = [int(sum(lengths))]
    group.attrs["file_layout"] = np.array([1])


def write_virtual_shell_file(basedir, basename, shell_nr, names=None):
    """
    Write a virtual HDF5 file linking the files of a lightcone shell, each map is one dataset in the file
    (nothing copied).

    The file is ``<basedir>/<basename>_shells/shell_<shell_nr>/<basename>.shell_<shell_nr>.virtual.hdf5``, and links the
    files by their names, so they can be moved together. Pixels of missing files are read as NaN.

    Returns the path of the virtual file.

    :param  basedir:    directory of the lightcone's map files
    :type   basedir:    str
    :param  basename:   name of the lightcone, e.g. "lightcone0"
    :type   basename:   str
    :param  shell_nr:   number of the shell
    :type   shell_nr:   int
    :param  names:      names of the maps to link. If None, every map of the shell's first file
    :type   names:      list of str
    """
    import h5py

    first_file = shell_file_name(basedir, basename, shell_nr, 0)
    virtual = VIRTUAL_SHELL_FILE_FORMAT.format(basedir=basedir, basename=basename, shell_nr=int(shell_nr))
    with h5py.File(first_file, "r") as infile, h5py.File(virtual, "w") as outfile:
        nr_files = int(np.ravel(infile["Shell"].attrs["nr_files_per_shell"])[0])

        _copy_shell_groups(infile, outfile)
        outfile["Shell"].attrs["nr_files_per_shell"] = [1]  # one file holding all of the shell
        outfile["Shell"].attrs["virtual_file_of"] = [nr_files]

        for name in list_maps(first_file) if names is None else names:
            first = infile[name]
            if isinstance(first, h5py.Group):
                _link_partial_map(
                    outfile,
                    first,
                    name,
                    [shell_file_name(basedir, basename, shell_nr, file_nr) for file_nr in range(nr_files)],
                )
                continue

            whole, _ = _whole_geometry(first)
            regions = _file_regions(first, whole)
            if len(regions) != nr_files:
                raise ValueError(f"the map {name} is split between {len(regions)} files, not the shell's {nr_files}")

            layout = h5py.VirtualLayout(shape=whole.shape, dtype=first.dtype)

            for file_nr, region in enumerate(regions):
                filename = shell_file_name(basedir, basename, shell_nr, file_nr)
                source = h5py.VirtualSource(os.path.basename(filename), name, shape=region.shape, dtype=first.dtype)
                layout[_region_slices(region, region.offset_in(whole))] = source
            dataset = outfile.create_virtual_dataset(name, layout, fillvalue=np.nan)

            for attr, value in first.attrs.items():
                dataset.attrs[attr] = value

            for attr, value in whole.attributes().items():  # the whole map's pixels
                dataset.attrs[attr] = value
    return virtual


def _shell_regions(basedir, basename, shell_nr, name):
    """

    Reads the lightcone shells file and returns the tuple containing (the whole maps geometry, the paths to the maps
    sub-regions, the first file's datasets attributes, lightcone metadata, dataset dtypes).

    :param  basedir:    directory of the lightcone's map files
    :type   basedir:    str
    :param  basename:   name of the lightcone
    :type   basename:   str
    :param  shell_nr:   number of the shell
    :type   shell_nr:   int
    :param  name:       name of the map
    :type   name:       str
    """
    import h5py

    from .snapshot_lightcone import read_lightcone_metadata

    first_file = shell_file_name(basedir, basename, shell_nr, 0)
    with h5py.File(first_file, "r") as infile:
        if name not in infile:
            raise KeyError(f"no map {name} in {first_file}: it has {list_maps(first_file)}")
        dataset = infile[name]
        if isinstance(dataset, h5py.Group):
            raise TypeError(f"the map {name} is a partial HEALPix map, put together by its pixels (see add_map)")
        whole, _ = _whole_geometry(dataset)
        regions = _file_regions(dataset, whole)
        attrs = dict(dataset.attrs)
        metadata = read_lightcone_metadata(dataset) or {}
        dtype = dataset.dtype
    files = [shell_file_name(basedir, basename, shell_nr, k) for k in range(len(regions))]
    return whole, list(zip(regions, files)), attrs, metadata, dtype


def write_joined_file(shells, filename, names=None):
    """
    Write a virtual HDF5 file joining the maps of offset beams written by write_shell (nothing copied).

    The maps are checked as they are joined (via SnapshotLightconeMap.join), and each joined map is the smallest
    rectangle of the lattice holding them.
    The files are linked by their paths relative to the joined file.

    Returns the joined file's path.

    :param  shells:     the shells holding the maps, each (basedir, basename, shell_nr)
    :type   shells:     list of tuple
    :param  filename:   path of the joined (virtual) file
    :type   filename:   str
    :param  names:      names of the maps to join. If None, every map of the first shell's first file
    :type   names:      list of str
    """
    import h5py

    from .snapshot_lightcone import write_lightcone_metadata

    shells = [(str(basedir), basename, int(shell_nr)) for basedir, basename, shell_nr in shells]
    if not shells:
        raise ValueError("no shells to join")

    filename = str(filename)
    if names is None:
        names = list_maps(shell_file_name(*shells[0], 0))
    os.makedirs(os.path.dirname(os.path.abspath(filename)), exist_ok=True)

    with h5py.File(filename, "w") as outfile:
        with h5py.File(shell_file_name(*shells[0], 0), "r") as infile:
            _copy_shell_groups(infile, outfile)
        outfile["Shell"].attrs["nr_files_per_shell"] = [1]
        outfile["Shell"].attrs["joined_shells"] = np.array(
            [f"{b}/{n}_shells/shell_{s}" for b, n, s in shells], dtype=object
        )

        for name in names:
            parts = [_shell_regions(*shell, name) for shell in shells]
            first_whole, _, first_attrs, first_metadata, dtype = parts[0]
            if isinstance(first_whole, HealpixGeometry):
                raise TypeError(
                    f"the map {name} is a HEALPix map: only gnomonic maps are joined, HEALPix maps are "
                    "put together by their pixels (SnapshotLightconeMap.add_map, partial maps)"
                )
            first_added = json.loads(_text(first_attrs["added"]))
            added = []

            for whole, _, attrs, metadata, _ in parts:
                if not first_whole.same_lattice(whole):
                    raise ValueError(f"maps are joined only on the same lattice: {whole!r} is not of {first_whole!r}")
                entries = json.loads(_text(attrs["added"]))
                _check_beams_joinable([first_added, entries], [first_metadata, metadata], f"the maps {name}")
                if _text(attrs["Units"]) != _text(first_attrs["Units"]):
                    raise ValueError(f"the maps {name} must be in the same units")
                added += entries

            # the smallest rectangle of the lattice holding every map, with no beam shape
            joined = _bounding_geometry([part[0] for part in parts], clear_beam=True)

            covered = np.zeros(joined.shape, dtype=bool)
            layout = h5py.VirtualLayout(shape=joined.shape, dtype=dtype)

            for whole, regions, *_ in parts:
                where = _region_slices(whole, whole.offset_in(joined))
                if np.any(covered[where]):
                    raise ValueError(f"the maps {name} overlap: {whole!r}")
                covered[where] = True
                for region, path in regions:
                    source = os.path.relpath(path, os.path.dirname(os.path.abspath(filename)))
                    layout[_region_slices(region, region.offset_in(joined))] = h5py.VirtualSource(
                        source, name, shape=region.shape, dtype=dtype
                    )
            dataset = outfile.create_virtual_dataset(name, layout, fillvalue=np.nan)
            for attr, value in first_attrs.items():
                dataset.attrs[attr] = value
            for attr, value in joined.attributes().items():
                dataset.attrs[attr] = value
            for attr in ("map_first_pixel", "map_shape", "file_layout"):
                if attr in dataset.attrs:
                    del dataset.attrs[attr]
            dataset.attrs["number_of_pixels"] = [int(joined.nr_pixels)]
            dataset.attrs["added"] = json.dumps(_merge_added(added))
            write_lightcone_metadata(dataset, {**first_metadata, **{k: None for k in BEAM_SETTING_NAMES}})
            _warn_distortion(joined, name)

    return filename
