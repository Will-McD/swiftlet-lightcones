#!/bin/env python
"""Utility functions for working with HEALPix maps."""

import os
import sys
import numpy as np
import healpy as hp
import h5py
import json
import time
import unyt
import lightcone_io.healpix_maps as hm
from . import snapshot_units as sw_units
from .threads import limit_openmp_threads
from . import hdf5stream_reader
from .flamingo_lightcones import flamingo_shell_redshift_box, flamingo_shell_redshift_file

__all__ = ["get_related_ipix", "write_rotated_lightcone_chunks", "sum_maps", "rotate_map", "rotate_map_fast"]


def get_related_ipix(ipix, nside, levels, ordering="ring"):
    """
    Returns the parent or child HEALPix pixel indices as a tuple (pixel indices at the new resolution, nside of the new
    map).

    :param  ipix:       pixel indices in the input map
    :type   ipix:       int or numpy.ndarray
    :param  nside:      nside of the input map
    :type   nside:      int
    :param  levels:     the change in HEALPix resolution, each level increases or decreases nside by a factor of 2:
                            levels > 0 returns child pixels at higher resolution
                            levels < 0 returns parent pixels at lower resolution
                            levels == 0 returns the input pixels unchanged
    :type   levels:     int
    :param  ordering:   HEALPix pixel ordering, either 'ring' or 'nested'
    :type   ordering:   str
    """
    # Ensure array
    ipix = np.atleast_1d(ipix)

    def _check_nside(nside, levels):
        """Check if the related map's nside is to low or to high."""
        nside_new = nside * (2**levels)
        return 16 > nside_new, 16384 < nside_new

    # check if related maps nside is not too large or too small before computing anything else.
    too_low, too_high = _check_nside(nside, levels)
    bad_nside_level_str = (
        "cannot {direction} an nside {nside} map with level {level}. The map you are requesting has {cause}, use a "
        "{resolution} value for levels"
    )

    if (levels > 0) and too_high:
        directions = ("increase", "nside > 16384", "lower")
        error_msg = bad_nside_level_str.format(
            direction=directions[0], nside=int(nside), level=int(levels), cause=directions[1], resolution=directions[2]
        )
        raise ValueError(error_msg)
    if (levels < 0) and too_low:
        directions = ("decrease", "nside < 16", "lower")
        error_msg = bad_nside_level_str.format(
            direction=directions[0], nside=int(nside), level=int(levels), cause=directions[1], resolution=directions[2]
        )
        raise ValueError(error_msg)

    # Check ordering
    if ordering not in ("ring", "nested"):
        raise ValueError("ordering must be either 'ring' or 'nested'")

    # Convert to nested ordering
    if ordering == "ring":
        ipix_nest = hp.ring2nest(nside, ipix)
    else:
        ipix_nest = ipix.copy()

    # Increase resolution and get child pixels
    if levels > 0:
        for _ in range(levels):
            ipix_nest = (4 * ipix_nest[:, None] + np.arange(4)).reshape(-1)
        nside_new = nside * (2**levels)

    # Decrease resolution and get parent pixels
    elif levels < 0:
        for _ in range(-levels):
            ipix_nest = ipix_nest // 4
        nside_new = nside // (2 ** (-levels))

    # Same resolution, no change
    else:
        nside_new = nside

    # Convert back to requested ordering
    if ordering == "ring":
        ipix_new = hp.nest2ring(nside_new, ipix_nest)
    else:
        ipix_new = ipix_nest

    return ipix_new, nside_new


def find_healpy_pixel_weights_dir(datapath=None):
    """
    Find the healpy pixel weights directory.

    Returns the first directory that contains a ``full_weights/`` folder. Checks, in order:

        #. the datapath argument
        #. the ``HEALPY_PIXEL_WEIGHTS`` environment variable
        #. ``<venv>/share/healpy-data``

    Raises FileNotFoundError if none are found.

    :param  datapath:   directory to check first for the pixel weights
    :type   datapath:   str
    """
    candidates = [
        datapath,
        os.environ.get("HEALPY_PIXEL_WEIGHTS"),
        os.path.join(sys.prefix, "share", "healpy-data"),
    ]
    candidates = [path for path in candidates if path]
    for path in candidates:
        if os.path.isdir(os.path.join(path, "full_weights")):
            return path
    raise FileNotFoundError(f"Could not find healpy pixel weights (no full_weights/ folder in any of: {candidates})")


def check_healpy_pixel_weights(nside, datapath=None):
    """
    Check that the healpy pixel weights file for this nside can be found, looks for
    ``<datapath>/full_weights/healpix_full_weights_nside_XXXX.fits``.

    Returns the datapath to pass to hp.map2alm.

    Raises FileNotFoundError if no directory holds the weights of this nside.

    :param  nside:      nside of the map
    :type   nside:      int
    :param  datapath:   directory to check first for the pixel weights
    :type   datapath:   str
    """
    filename = os.path.join("full_weights", f"healpix_full_weights_nside_{int(nside):04d}.fits")
    candidates = [
        datapath,
        os.environ.get("HEALPY_PIXEL_WEIGHTS"),
        os.path.join(sys.prefix, "share", "healpy-data"),
    ]
    candidates = [path for path in candidates if path]
    for path in candidates:
        if os.path.isfile(os.path.join(path, filename)):
            return path
    raise FileNotFoundError(f"No healpy pixel weights for nside={nside}: no {filename} in any of {candidates}")


def healpy_pixel_weights_available(nside=None, datapath=None):
    """
    Returns True if healpy pixel weights can be found, otherwise False.

    :param  nside:      nside of the map. If None, check for any pixel weights
    :type   nside:      int
    :param  datapath:   directory to check first for the pixel weights
    :type   datapath:   str
    """
    try:
        if nside is None:
            find_healpy_pixel_weights_dir(datapath)
        else:
            check_healpy_pixel_weights(nside, datapath)
    except FileNotFoundError:
        return False
    return True


def get_common_maps(filenames):
    """
    Returns a list of all dataset names common to all files.

    :param  filenames:  paths to the .hdf5 files
    :type   filenames:  list
    """
    # check for common datasets:
    if len(filenames) == 0:
        raise ValueError("get_common_maps needs at least one file")
    # check for common datasets:
    all_map_names = []
    for file_name in filenames:
        with h5py.File(file_name, "r") as f:
            all_map_names.append({name for name in f if "nside" in f[name].attrs})

    return sorted(set.intersection(*all_map_names))


def read_rotation_angles(filename):
    """
    Read 'theta' (co-latitude) and 'phi' (longitude) angles from hdf5 file (assuming angles are in radians).

    Returns a tuple of (co-latitude, longitude) in degrees.

    :param  filename:   path to the .hdf5 file containing the rotation angles
    :type   filename:   str
    """
    with h5py.File(filename, "r") as rotation_data:
        rot_val = rotation_data["shells"]
        longitude = (rot_val["phi"][:] * 180 / np.pi * unyt.deg).astype(np.float64)
        latitude = (rot_val["theta"][:] * 180 / np.pi * unyt.deg).astype(np.float64)

    return latitude, longitude


def rotate_map(base_map, theta, phi, ell_max=None, map_rotator_object=None):
    """
    Rotate given map using alm space via the co-latitude and longitude passed as theta and phi.

    Returns a tuple, (rotated map, rotator object)

    :param  base_map:           healpix map to rotate
    :type   base_map:           numpy.ndarray
    :param  theta:              co-latitude rotation angle (units of deg or equivalent)
    :type   theta:              unyt.array.unyt_quantity
    :param  phi:                longitude rotation angle (units of deg or equivalent)
    :type   phi:                unyt.array.unyt_quantity
    :param  ell_max:            maximum multipole used in the rotation
    :type   ell_max:            int
    :param  map_rotator_object: rotator to use. If None, one is created from theta and phi
    :type   map_rotator_object: healpy.rotator.Rotator
    """
    if theta == 0.0 and phi == 0.0:
        return base_map, map_rotator_object
    if map_rotator_object is None:
        map_rotator_object = hp.Rotator(rot=[theta.to_value(unyt.deg), phi.to_value(unyt.deg)], inv=True, deg=True)

    # pixel weights only if they are installed: never let healpy try to download them
    nside = hp.npix2nside(len(base_map))
    use_pixel_weights = healpy_pixel_weights_available(nside=nside)
    datapath = check_healpy_pixel_weights(nside) if use_pixel_weights else None

    with limit_openmp_threads():  # healpy alm transforms use threads set by SWIFTLET_MAX_THREADS
        rotated = map_rotator_object.rotate_map_alms(
            base_map.astype(np.float64), use_pixel_weights=use_pixel_weights, lmax=ell_max, datapath=datapath
        )
    return rotated, map_rotator_object


def rotate_map_fast(base_map, theta, phi, nside, ell_max=None, map_rotator_object=None, map2alm_iter=3):
    """
    Rotate a given map in alm space via the passed as theta (co-latitude) and phi (longitude), using the healpix map
    pixel weights if possible.

    Returns a tuple (rotated map, rotator object)

    :param  base_map:           healpix map to rotate
    :type   base_map:           numpy.ndarray
    :param  theta:              co-latitude rotation angle (units of deg or equivalent)
    :type   theta:              unyt.array.unyt_quantity
    :param  phi:                longitude rotation angle (units of deg or equivalent)
    :type   phi:                unyt.array.unyt_quantity
    :param  nside:              nside of the rotated map
    :type   nside:              int
    :param  ell_max:            maximum multipole used in the rotation
    :type   ell_max:            int
    :param  map_rotator_object: rotator to use. If None, one is created from theta and phi
    :type   map_rotator_object: healpy.rotator.Rotator
    :param  map2alm_iter:       iterations of healpy's map2alm (3, healpy's default; fewer is faster but less exact)
    :type   map2alm_iter:       int
    """
    if theta == 0.0 and phi == 0.0:
        return base_map, map_rotator_object
    if map_rotator_object is None:
        map_rotator_object = hp.Rotator(rot=[theta.to_value(unyt.deg), phi.to_value(unyt.deg)], inv=True, deg=True)

    # map2alm uses the weights of the map being rotated, whatever the nside it is rotated to
    HEALPY_PIXEL_WEIGHTS = check_healpy_pixel_weights(hp.npix2nside(len(base_map)))

    with limit_openmp_threads():  # healpy alm transforms use threads set by SWIFTLET_MAX_THREADS
        alm = hp.map2alm(
            base_map.astype(np.float64),
            lmax=ell_max,
            use_pixel_weights=True,
            iter=map2alm_iter,
            datapath=HEALPY_PIXEL_WEIGHTS,
        )
        alm_rot = map_rotator_object.rotate_alm(alm, lmax=ell_max)
        map_rot = hp.alm2map(alm_rot, nside=nside, lmax=ell_max)

    return map_rot, map_rotator_object


_UNSET = object()

# healpy ud_grade's power to downsample each lightcone map with: -2 sums the pixels, 0 averages them.
# The same as lightcone_io.downsample_maps.get_power, which can't be imported without mpi4py, so we redefine it here.
_SUMMED, _AVERAGED = -2, 0
DOWNSAMPLE_POWERS = {
    "TotalMass": _SUMMED,
    "DarkMatterMass": _SUMMED,
    "NeutrinoMass": _SUMMED,
    "SmoothedGasMass": _SUMMED,
    "UnsmoothedGasMass": _SUMMED,
    "StellarMass": _SUMMED,
    "BlackHoleMass": _SUMMED,
    "StarFormationRate": _SUMMED,
    "XrayErositaLowIntrinsicPhotons": _SUMMED,
    "XrayErositaLowIntrinsicEnergies": _SUMMED,
    "XrayErositaHighIntrinsicPhotons": _SUMMED,
    "XrayErositaHighIntrinsicEnergies": _SUMMED,
    "XrayROSATIntrinsicPhotons": _SUMMED,
    "XrayROSATIntrinsicEnergies": _SUMMED,
    "ComptonY": _AVERAGED,
    "DopplerB": _AVERAGED,
    "DM": _AVERAGED,
}


def downsample_power_of(map_name):
    """
    Returns healpy ud_grade's power to downsample a lightcone map.

    Powers = -2 to sum the pixels and 0 to average them. Read from the same table as given in
    lightcone_io.downsample_maps.get_power, but kept here as that module needs mpi4py, which is optional for SWIFTLET.

    Raises KeyError for a map with no power known.

    :param  map_name:   name of the lightcone map, e.g. "TotalMass"
    :type   map_name:   str
    """
    if map_name not in DOWNSAMPLE_POWERS:
        raise KeyError(
            f"unknown downsampling power for {map_name!r}, add it to swiftlet.healpix_map_utils.DOWNSAMPLE_POWERS"
        )
    return DOWNSAMPLE_POWERS[map_name]


# default compression of the maps written by sum_maps and write_rotated_lightcone_chunks
MAP_DSET_KWARGS = {"compression": "gzip", "compression_opts": 4, "shuffle": True}


def _rotation_groups(theta_deg, phi_deg):
    """
    Group consecutive shells (maps) with the same rotation angles.

    Returns a list of (first, stop) positions of each group.

    :param  theta_deg:  co-latitude of each shell's rotation [deg]
    :type   theta_deg:  numpy.ndarray
    :param  phi_deg:    longitude of each shell's rotation [deg]
    :type   phi_deg:    numpy.ndarray
    """
    theta_deg = np.asarray(theta_deg, dtype=float)
    phi_deg = np.asarray(phi_deg, dtype=float)
    if len(theta_deg) == 0:  # no groups based on rotations
        return []
    change = np.flatnonzero((np.diff(theta_deg) != 0) | (np.diff(phi_deg) != 0)) + 1
    edges = np.concatenate([[0], change, [len(theta_deg)]]).astype(int)
    return [(int(first), int(stop)) for first, stop in zip(edges[:-1], edges[1:])]


class _ShellMaps:
    """
    The maps of the shells of a lightcone read as LightconeIO's shell arrays (basedir and basename), or one file per
    shell from a formatted path with a {file_nr} (or {shell_nr}) field.

    :param  basedir:    directory of the lightcone_io maps, or the formatted path of one file per shell
    :type   basedir:    str
    :param  basename:   base name of the lightcone_io map files, or None for a formatted path
    :type   basename:   str
    :param  remote_dir: remote directory the files are in, or None for files on disk
    :type   remote_dir: hdfstream.RemoteDirectory
    """

    def __init__(self, basedir, basename, remote_dir=None):
        self.remote_dir = remote_dir
        if basename is None:
            if "{file_nr" not in str(basedir) and "{shell_nr" not in str(basedir):
                raise ValueError(
                    f"without a basename, basedir must be a formatted path with a {{file_nr}} (or {{shell_nr}}) field "
                    f"for the shell number, not {basedir!r}"
                )
            self.infile_format, self.shell_arr = str(basedir), None
        else:
            self.infile_format, self.shell_arr = None, hm.ShellArray(basedir, basename, remote_dir=remote_dir)

    def filename(self, shell_nr):
        """Path of a shell's file from a formatted path."""
        return self.infile_format.format(file_nr=int(shell_nr), shell_nr=int(shell_nr))

    @property
    def nr_shells(self):
        """The Number of shells from a formatted path found."""
        if self.shell_arr is not None:
            return self.shell_arr.nr_shells
        # search consecutive file numbers until the paths no longer exist
        nr_shells = 0
        while hdf5stream_reader.file_exists(self.filename(nr_shells), self.remote_dir):
            nr_shells += 1
        return nr_shells

    def map_names(self, shell_nr):
        """Names of the maps (i.e. hdf5 datasets with an nside) of a shell."""
        if self.shell_arr is not None:
            return list(self.shell_arr[int(shell_nr)].map_names)
        filename = self.filename(shell_nr)
        if not hdf5stream_reader.file_exists(filename, self.remote_dir):
            raise FileNotFoundError(f"no file for shell {shell_nr}: {filename}")
        with hdf5stream_reader.open_file(filename, self.remote_dir) as infile:
            return [name for name in infile if "nside" in infile[name].attrs]

    def nside(self, shell_nr, name):
        """Nside of a shell's map."""
        if self.shell_arr is not None:
            return int(self.shell_arr[int(shell_nr)][name].nside)
        with hdf5stream_reader.open_file(self.filename(shell_nr), self.remote_dir) as infile:
            return int(np.ravel(infile[name].attrs["nside"])[0])

    def read(self, shell_nr, name):
        """A map as a unyt array if its units are in its attributes (the same as lightcone_io)."""
        if self.shell_arr is not None:
            return self.shell_arr[int(shell_nr)][name][...]
        with hdf5stream_reader.open_file(self.filename(shell_nr), self.remote_dir) as infile:
            dataset = infile[name]
            values = dataset[...]
            try:
                from lightcone_io.units import units_from_attributes

                return unyt.unyt_array(values, units_from_attributes(dataset))
            except KeyError:  # no units in the attributes
                return values


def write_rotated_lightcone_chunks(
    basedir,
    basename,
    map_names,
    theta_arr_deg,
    phi_arr_deg,
    output_filename,
    output_nside,
    remote_dir=None,
    shell_range=None,
    unit_conversion_func=None,
    rotate_nside=None,
    ell_max=None,
    save_chunks=False,
    hdf5_dset_kwargs=_UNSET,
    shell_redshift_file=None,
    map2alm_iter=3,
):
    """
    Make an integrated HEALPix map for a given set of rotation angles per shell by summing all shells along the line of
    sight that share the same angles.

    Each chunk is rotated and the sum of all chunks is written to the output file.
    Consecutive shells (maps), with the same rotation angles are grouped together into chunks. Each chunk's shells
    are summed, rotated by the chunk's angles (unless both are zero) and then written to the output file, map by map.
    Only one map's chunk and total are held in memory at a time.

    For FLAMINGO lightcones (built on-the-fly) they are read with LightconeIO's as a Shell Array, in which case a
    basedir and basename need to be given as done when reading maps with LightconeIO.
    For non-standard FLAMINGO lightcones or any other set of healpix maps stored as hdf5 files, pass a formatted path
    as basedir that points towrds the file holding the maps and set basename=None.

    :param  basedir:                diirectory containing the lightcone healpix maps, or a formatted path to one file
                                    per shell with a {file_nr} (or {shell_nr}) field for the shell number, as sum_maps
                                    takes, e.g. "maps/lightcone0.shell_{file_nr}.hdf5"
    :type   basedir:                str
    :param  basename:               base name of the lightcone healpix map files, or None if basedir is a formatted
    :type   basename:               str or None
    :param  map_names:              map names (quantities or datasets) to sum and rotate in chunks, e.g. ["TotalMass"]
    :type   map_names:              list
    :param  theta_arr_deg:          theta (co-latitude) values per shell [deg]
    :type   theta_arr_deg:          numpy.ndarray or unyt.array.unyt_array
    :param  phi_arr_deg:            phi (longitude) values per shell [deg]
    :type   phi_arr_deg:            numpy.ndarray or unyt.array.unyt_array
    :param  output_filename:        path of the .hdf5 file to write
    :type   output_filename:        str
    :param  output_nside:           nside of the output maps
    :type   output_nside:           int
    :param  remote_dir:             for reading healpix maps from a remote directory as done with lightcone_io
    :type   remote_dir:             str
    :param  shell_range:            shell number of the minimum and maximum shell to consider. If None, use all shells
    :type   shell_range:            tuple
    :param  unit_conversion_func:   optional function for additional unit conversion prior to rotating maps
    :type   unit_conversion_func:   function
    :param  rotate_nside:           nside the maps are rotated at. If None, the nside of the maps (read from the first
                                    shell's first map) is used.
    :type   rotate_nside:           int
    :param  ell_max:                maximum multipole used in the rotation
    :type   ell_max:                int
    :param  save_chunks:            If True, write each individual chunk to the output file
    :type   save_chunks:            bool
    :param  hdf5_dset_kwargs:       keyword arguments passed to h5py create_dataset.
                                    If not given, use gzip compression level 9 with shuffle.
                                    If None, default h5py compression applied
    :type   hdf5_dset_kwargs:       dict
    :param  shell_redshift_file:    path of the file of the shells' redshift ranges (a row of minimum and maximum
                                    redshift per shell, comma separated). If None, FLAMINGO's file for the box size in
                                    basedir ("L1" for L1000 boxes, "L2p8" for L2800)
    :type   shell_redshift_file:    str
    :param  map2alm_iter:           iterations of healpy's map2alm when rotating with pixel weights (rotate_map_fast)
    :type   map2alm_iter:           int
    """
    if hdf5_dset_kwargs is _UNSET:
        hdf5_dset_kwargs = dict(MAP_DSET_KWARGS)
    elif hdf5_dset_kwargs is None:
        hdf5_dset_kwargs = {}

    def write_dataset(group, name, data):
        """Write a map to the output file (or a group of it), replacing any existing dataset with the same name."""
        if name in group:
            del group[name]
        group.create_dataset(name, data=data, dtype=np.float64, **hdf5_dset_kwargs)

    # Open the maps of the lightcone's shells
    shell_maps = _ShellMaps(basedir, basename, remote_dir=remote_dir)

    if shell_range is None:
        shell_numbers = np.arange(shell_maps.nr_shells)
        if len(shell_numbers) == 0:
            raise FileNotFoundError(f"no lightcone shells found for {basedir!r}")
    else:
        shell_numbers = np.arange(shell_range[0], shell_range[1] + 1)

    # rotation angles
    theta_arr_deg = sw_units.apply_expected_units(theta_arr_deg, unyt.Unit("degree"))[shell_numbers]  # check units
    phi_arr_deg = sw_units.apply_expected_units(phi_arr_deg, unyt.Unit("degree"))[shell_numbers]  # check units

    # group shells by rotation angles
    chunks = _rotation_groups(theta_arr_deg.to_value("degree"), phi_arr_deg.to_value("degree"))

    # angles to rotate each group by
    theta_rot = unyt.unyt_array([theta_arr_deg[first].to_value("degree") for first, _ in chunks], "degree")
    phi_rot = unyt.unyt_array([phi_arr_deg[first].to_value("degree") for first, _ in chunks], "degree")
    nrot = len(chunks)

    # check every shell has the maps before anything is read or written
    for shell_nr in shell_numbers:
        available = shell_maps.map_names(shell_nr)
        for map_quantity in map_names:
            if map_quantity not in available:
                raise ValueError(f"{map_quantity} not found in shell {shell_nr}\nAvailable maps: {available}")

    # rotate at the nside of the maps, but nside 16384 maps at 8192 due to current limits of healpy
    if rotate_nside is None:
        input_nside = shell_maps.nside(shell_numbers[0], map_names[0])
        rotate_nside = 8192 if input_nside == 16384 else input_nside

    in_npix = hp.nside2npix(rotate_nside)
    out_npix = hp.nside2npix(output_nside)

    # the redshift range of each shell
    if shell_redshift_file is None:
        # if None assume FLAMINGOs shell redshifts
        shell_redshift_file = flamingo_shell_redshift_file(flamingo_shell_redshift_box(basedir))
    redshifts = np.loadtxt(shell_redshift_file, delimiter=",", ndmin=2)[shell_numbers, :]

    update_str = (
        f"total number of rotations:\t{nrot}\ntotal range of shell numbers:\t{shell_numbers[0]}, {shell_numbers[-1]}\n"
        f"total redshift range:\t{redshifts[0, 0]:.3f}, {redshifts[-1, 1]:.3f}"
    )
    print(update_str)

    with h5py.File(output_filename, "w") as outfile:
        print(f"write to file: {output_filename}\n")

        # add metadata attrs to output file
        metadata = outfile.create_group("metadata")
        metadata.attrs["lightcone"] = [basename if basename is not None else str(basedir)]
        metadata.attrs["angles"] = np.vstack((theta_rot.to_value("degree"), phi_rot.to_value("degree"))).T
        metadata.attrs["nside_rotate"] = [rotate_nside]
        metadata.attrs["nside"] = [output_nside]
        metadata.attrs["redshift"] = redshifts
        metadata.attrs["shell_numbers"] = shell_numbers

        chunk_groups = []
        if save_chunks:
            for chunk_nr, (first, stop) in enumerate(chunks):
                chunk_group = outfile.create_group(f"chunk_{chunk_nr}")
                chunk_group.attrs["redshift_range"] = (redshifts[first, 0], redshifts[stop - 1, 1])
                chunk_group.attrs["shell_numbers"] = shell_numbers[first:stop]
                chunk_group.attrs["nside"] = [output_nside]
                chunk_group.attrs["chunk_nr"] = [chunk_nr]
                chunk_group.attrs["lightcone"] = [basename if basename is not None else str(basedir)]
                chunk_group.attrs["chunk_rotation_angles"] = (theta_rot[chunk_nr], phi_rot[chunk_nr])
                chunk_groups.append(chunk_group)

        # sum chunks one map at a time and rotate each chunk after it is summed.
        for map_quantity in map_names:
            downsample_power = downsample_power_of(map_quantity)
            integrated_map = np.zeros(out_npix, dtype=np.float64)

            for chunk_nr, (first, stop) in enumerate(chunks):
                # give update
                print(
                    f"{map_quantity}: chunk {chunk_nr + 1}/{nrot}, shells {shell_numbers[first]}-"
                    f"{shell_numbers[stop - 1]}",
                    flush=True,
                )

                # combine the chunk's shells
                chunk_map = np.zeros(in_npix, dtype=np.float64)
                for shell_nr in shell_numbers[first:stop]:
                    # load data with correct units
                    if unit_conversion_func is None:
                        data = np.asarray(shell_maps.read(shell_nr, map_quantity))
                    else:
                        data = np.asarray(unit_conversion_func(shell_maps.read(shell_nr, map_quantity)))
                    # check if output map needs to be downsampled again
                    if hp.npix2nside(len(data)) != rotate_nside:
                        print(f"\tdownsampling {map_quantity} from nside {hp.npix2nside(len(data))} -> {rotate_nside}")
                        data = hp.ud_grade(data.astype(np.float64), nside_out=rotate_nside, power=downsample_power)

                    # add map to chunk total
                    chunk_map += data
                    del data
                # rotate the chunk by its angles
                if theta_rot[chunk_nr] != 0.0 or phi_rot[chunk_nr] != 0.0:
                    print(
                        f"\trotating chunk {chunk_nr}, map: {map_quantity}\n"
                        f"\t\ttheta, phi: {theta_rot[chunk_nr]:.3f}, {phi_rot[chunk_nr]:.3f}",
                        flush=True,
                    )

                if healpy_pixel_weights_available(nside=rotate_nside):
                    map_rot, __ = rotate_map_fast(
                        chunk_map,
                        theta_rot[chunk_nr],
                        phi_rot[chunk_nr],
                        nside=output_nside,
                        ell_max=ell_max,
                        map_rotator_object=None,
                        map2alm_iter=map2alm_iter,
                    )
                else:
                    map_rot, __ = rotate_map(
                        chunk_map,
                        theta_rot[chunk_nr],
                        phi_rot[chunk_nr],
                        ell_max=ell_max,
                        map_rotator_object=None,
                    )
                del chunk_map
                if hp.npix2nside(len(map_rot)) != output_nside:
                    print(f"\tdownsampling {map_quantity} from nside {hp.npix2nside(len(map_rot))} -> {output_nside}")
                    map_rot = hp.ud_grade(map_rot, nside_out=output_nside, power=downsample_power)

                # save rotated chunk
                if save_chunks:
                    print("\twriting lightcone chunk to file...", flush=True)
                    write_dataset(chunk_groups[chunk_nr], map_quantity, map_rot)

                # add rotated map to integrated map
                integrated_map += map_rot
                del map_rot
                print(f"\tupdated running total: \t{np.sum(integrated_map):.4e}", flush=True)

            print(f"\nwriting dataset {map_quantity}", flush=True)
            write_dataset(outfile, map_quantity, integrated_map)
            print(f"{map_quantity} final total:\t{np.sum(integrated_map):.4e}")
            del integrated_map


def _normalise_attr(value):
    """Convert an attribute value to a NumPy array with bytes decoded to str."""
    arr = np.asarray(value)
    if arr.dtype.kind == "S":  # use fixed-length bytes
        arr = np.char.decode(arr, "utf-8")
    elif arr.dtype.kind == "O":  # object arrays as variable-length strings
        arr = np.vectorize(lambda x: x.decode("utf-8") if isinstance(x, bytes) else x, otypes=[object])(arr)
    return arr


def _attrs_equal(a, b):
    """True if two attribute values are equal."""
    a, b = _normalise_attr(a), _normalise_attr(b)
    try:
        return bool(np.array_equal(a, b))
    except TypeError:
        return bool(a.shape == b.shape and all(x == y for x, y in zip(a.ravel(), b.ravel())))


def _files_of_map(
    name,
    infiles,
    skip_missing_file,
    vary_per_file_attr_names=("Started", "NumberOfParticles", "zmax", "zmin", "EmptySelection", "added"),
):
    """
    Returns the input files to sum a map over, as a list of (file number, filename).

    This only includes files holding the desired maps that have: 1) an nside attribute, 2) the same shape
    (number of pixels) and 3) the same attributes (name and value), except for attributes listed in
    vary_per_file_attr_names.

    Raises KeyError for a file without the map (unless skip_missing_file), and ValueError for a map of another shape or
    with other attributes.

    """
    files, first = [], None
    for file_nr, filename in infiles:
        with h5py.File(filename, "r") as infile:
            if name not in infile:
                if skip_missing_file:
                    print(f"\t{name} missing from {filename}, skipping it as instructed", flush=True)
                    continue
                raise KeyError(f"{name} not found in {filename}")
            dataset = infile[name]
            if "nside" not in dataset.attrs:  # do not trust a map with no nside attr
                continue
            if first is None:
                first = (filename, dataset.shape, dict(dataset.attrs))
            else:
                if dataset.shape != first[1]:
                    raise ValueError(f"{name} of {filename} has shape {dataset.shape}, not {first[1]} as in {first[0]}")
                # maps summed must have the same nside, units ...
                for key, value in dataset.attrs.items():
                    if key in vary_per_file_attr_names:
                        continue
                    if key not in first[2] or not _attrs_equal(value, first[2][key]):
                        raise ValueError(f"{name} of {filename}: attribute {key} differs from {first[0]}")
        files.append((file_nr, filename))
    return files


def sum_maps(
    file_numbers,
    infile_format,
    outfile,
    map_names,
    required_groups=("InternalCodeUnits", "Units", "Shell", "__xrayInfo"),
    skip_missing_file=False,
    chunk_size=None,
    progress=True,
    hdf5_dset_kwargs=None,
):
    """
    Write a new .hdf5 file with the datasets being the sum total of the input files datasets.

    The summed map keeps the attributes of the map in the first input file, its dtype and its HDF5 chunks (if it is
    chunked), and the required groups of the first file are copied.
    If chunk_size is None, add whole maps together, otherwise if in blocks of chunk_size pixels.


    :param  file_numbers:       index number of the input files to sum
    :type   file_numbers:       list
    :param  infile_format:      formatted path to the input files of a given file number: path/input/file_{file_nr}.hdf5
    :type   infile_format:      str
    :param  outfile:            path and name of the file that will be written
    :type   outfile:            str
    :param  map_names:          map names to sum together. If ['common'] use all maps that are found in every input file
    :type   map_names:          list
    :param  required_groups:    required groups with essential attributes for lightcone_io maps
    :type   required_groups:    tuple
    :param  skip_missing_file:  if True, skip missing files (and files without a map) instead of raising an exception
    :type   skip_missing_file:  bool
    :param  chunk_size:         the number of pixels summed at once, rounded up to the nearest whole number of HDF5
                                chunks of the summed map. If None, each map is summed whole
    :type   chunk_size:         bool
    :param  progress:           If True, report the progress through each map and file
    :type   progress:           bool
    :param  hdf5_dset_kwargs:   keyword arguments of h5py's create_dataset for the summed maps. If None, default to
                                shuffle and gzip level 4. Give {} for no compression
    :type   hdf5_dset_kwargs:   dict
    """
    if chunk_size is not None:
        chunk_size = int(chunk_size)
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be at least 1, not {chunk_size}")
    dset_kwargs = dict(MAP_DSET_KWARGS if hdf5_dset_kwargs is None else hdf5_dset_kwargs)

    # collect the input files, with their file numbers, and make sure they exist
    infiles = []
    for file_nr in file_numbers:
        filename = infile_format.format(file_nr=file_nr)
        if os.path.exists(filename):
            infiles.append((file_nr, filename))
        elif skip_missing_file:
            print(f"missing file\t: {filename}")
        else:
            raise FileNotFoundError(f"input file not found: {filename}")

    if not infiles:
        raise FileNotFoundError(f"none of the input files exist: {infile_format}")

    # gather map names
    if map_names[0] == "common":
        common_map_names = get_common_maps([filename for _, filename in infiles])
    else:
        common_map_names = map_names

    print("Selected Maps:")
    for map_name in common_map_names:
        print(f"\t {map_name}")

    # the files of every map, checked before any summing
    files_of = {name: _files_of_map(name, infiles, skip_missing_file) for name in common_map_names}

    started = time.perf_counter()  # used to track progress and report time taken

    # create output files and iterate through input files
    print(f"\nwriting output:\t{outfile}", flush=True)

    with h5py.File(outfile, "w") as out:
        # copy over the static, required groups of the first file
        with h5py.File(infiles[0][1], "r") as infile:
            for group in required_groups:
                if group in infile:
                    infile.copy(group, out)

        # iterate through each map
        for map_idx, name in enumerate(common_map_names):
            # collect all files with this map
            files = files_of[name]
            if not files:
                print(f"[{map_idx + 1}/{len(common_map_names)}] {name}: in no input file, not summed", flush=True)
                continue

            print(f"[{map_idx + 1}/{len(common_map_names)}] Summing {name} over {len(files)} files", flush=True)

            # get the summed maps  shape, dtype, attributes and HDF5 chunks from the first file
            with h5py.File(files[0][1], "r") as first:
                template = first[name]
                kwargs = dict(dset_kwargs)
                if "chunks" not in kwargs:
                    filtered = any(kwargs.get(key) for key in ("compression", "shuffle", "fletcher32", "scaleoffset"))
                    kwargs["chunks"] = template.chunks or (True if filtered else None)
                output_dataset = out.create_dataset(name, shape=template.shape, dtype=template.dtype, **kwargs)
                for key, value in template.attrs.items():
                    output_dataset.attrs[key] = value

            # include the swiftlet map's record of the particles added
            if "added" in output_dataset.attrs:
                added = []
                for _, filename in files:
                    with h5py.File(filename, "r") as infile:
                        value = infile[name].attrs["added"]
                        added.extend(json.loads(value.decode() if isinstance(value, bytes) else str(value)))
                output_dataset.attrs["added"] = json.dumps(added)

            # sum the map block by block
            # each block is whole HDF5 chunks of the summed map or the number of pixels of chunk_size is None
            npix = output_dataset.shape[0]
            step = npix if chunk_size is None else chunk_size
            if output_dataset.chunks is not None:
                chunk_rows = output_dataset.chunks[0]
                step = -(-step // chunk_rows) * chunk_rows
            step = max(min(step, npix), 1)

            # sums of floats in double precision, of whole numbers as 64 bit integers
            sum_dtype = np.float64 if np.issubdtype(output_dataset.dtype, np.inexact) else np.int64

            # one input block at a time, read into the same array
            block = np.empty((step,) + output_dataset.shape[1:], dtype=output_dataset.dtype)

            map_started = time.perf_counter()  # to track time per map for progress report
            map_total = 0.0  # track the maps running totals
            next_report = 10  # how many iterations per progress update
            reads_done = 0  # track number of times dataser is read
            nr_reads = -(-npix // step) * len(files)

            # iterate through blocks
            for start in range(0, npix, step):
                end = min(start + step, npix)
                total = np.zeros((end - start,) + output_dataset.shape[1:], dtype=sum_dtype)
                part = block[: end - start]

                # iterate through files with the map
                for _, filename in files:
                    with h5py.File(filename, "r") as infile:
                        infile[name].read_direct(part, np.s_[start:end])
                    total += part
                    reads_done += 1

                    # give progress update
                    done = 100 * reads_done / nr_reads  # progress through the map
                    if progress and done >= next_report:
                        elapsed = time.perf_counter() - map_started
                        print(
                            f"\t\t{name}: {done:5.1f} % ({reads_done}/{nr_reads} reads of {len(files)} files), "
                            f"{elapsed:.1f} s, about {elapsed * (nr_reads - reads_done) / reads_done:.1f} s left",
                            flush=True,
                        )

                        next_report = 10 * (int(done) // 10 + 1)  # update when next report will be given

                # add to output map
                output_dataset[start:end] = total.astype(output_dataset.dtype, copy=False)
                map_total += float(np.sum(total, dtype=np.float64))
                del total, part
            del block

            print(
                f"Summed map: {name}\n\ttotal: {map_total:.3e}\n\t{len(files)} files in "
                f"{time.perf_counter() - map_started:.1f} s ({time.perf_counter() - started:.1f} s so far)",
                flush=True,
            )
    return None
