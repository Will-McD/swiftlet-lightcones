#!/bin/env python

"""
Mask selection of haloes for a given radius and mass range.

This module runs with MPI only and needs both mpi4py and virgodc which are optionally installed
(pip install "swiftlet-lightcones[mpi]").

This module runs with MPI only. It needs mpi4py and virgodc (which are optionally installed;
pip install "swiftlet-lightcones[mpi]") and h5py built with parallel HDF5.
write_binary_masks checks all three before it starts, and stops with an error if any are missing.
"""

import os

__all__ = ["write_binary_masks"]

PARALLEL_HDF5_HINT = (
    "write_binary_masks writes the masks with every MPI rank into the same file, so it needs h5py built with parallel "
    "HDF5 (i.e. h5py.get_config().mpi is True). h5py from PyPI is built without it,build h5py against a parallel HDF5: "
    "HDF5_MPI=ON CC=mpicc pip install --no-binary=h5py h5py"
)

import numpy as np
import h5py
import healpy as hp
import unyt
from pathlib import Path
from lightcone_io.units import units_from_attributes
from .snapshot_redshifts import snapshots_in_range
from .mpi_support import import_mpi, import_virgo_mpi
from .simulation_suites import Simulation, output_redshifts
from .flamingo_lightcones import flamingo_shell_redshift_box, flamingo_shell_redshift_file
import datetime as dt
from contextlib import ExitStack


def check_mpi(comm):
    """
    Check that 1) mpi4py and virgodc are installed, 2) comm is an MPI communicator, and 3) h5py can write in parallel.

    Raises ImportError if mpi4py or virgodc is missing, TypeError if comm isn't an MPI communicator, and RuntimeError if
    h5py was built without parallel HDF5, each saying how to fix it.

    :param  comm:   MPI communicator to make the masks with
    :type   comm:   mpi4py.MPI.Comm
    """
    MPI = import_mpi()
    import_virgo_mpi()
    if not isinstance(comm, MPI.Comm):
        raise TypeError(
            f"write_binary_masks needs an MPI communicator as comm (e.g. mpi4py.MPI.COMM_WORLD), not "
            f"{type(comm).__name__}"
        )
    if not h5py.get_config().mpi:
        raise RuntimeError(PARALLEL_HDF5_HINT)


def message(m, comm):
    """
    Print a message with a timestamp on rank 0 only.

    :param  m:      message to print
    :type   m:      str
    :param  comm:   MPI communicator
    :type   comm:   mpi4py.MPI.Comm
    """
    if comm.Get_rank() == 0:
        current_time = dt.datetime.now()
        time_str = current_time.strftime("%H:%M:%S")
        print(f"[@{time_str}]:\t" + m)


def rank_message(m, comm):
    """
    Print a message with a timestamp and the rank number on each rank.

    :param  m:      message to print
    :type   m:      str
    :param  comm:   MPI communicator
    :type   comm:   mpi4py.MPI.Comm
    """
    current_time = dt.datetime.now()
    time_str = current_time.strftime("%H:%M:%S")
    print(f"[Rank {comm.Get_rank():03d}] [@{time_str}]" + m)


def attr_scalar(value):
    """
    Correctly return HDF5 attributes that are conceptually scalar but are stored as a length-1 array.

    :param  value:  HDF5 attribute value
    :type   value:  scalar or numpy.ndarray
    """
    return np.asarray(value).flat[0]


def native_endian(arr):
    """
    Convert an array to native byte order.

    :param  arr:    array to convert
    :type   arr:    numpy.ndarray
    """
    return arr.astype(arr.dtype.newbyteorder("="))


def exchange_particles(part_dest, arrays, comm):
    """
    Verbatim copy of lightcone_io.smoothed_map.exchange_particles that cannot be simply imported.

    Send each element of the arrays to its destination rank.

    Returns a list of the arrays received by this rank.

    :param  part_dest:  destination rank of each element
    :type   part_dest:  numpy.ndarray
    :param  arrays:     1D or 2D arrays to exchange between ranks
    :type   arrays:     list
    :param  comm:       MPI communicator
    :type   comm:       mpi4py.MPI.Comm
    """
    _, psort = import_virgo_mpi()
    send_arrays = []
    order = np.argsort(part_dest)
    for array in arrays:
        send_arrays.append(native_endian(array[order, ...]))

    send_count = np.bincount(part_dest, minlength=comm.Get_size())
    recv_count = np.zeros_like(send_count)
    comm.Alltoall(send_count, recv_count)
    send_offset = np.cumsum(send_count) - send_count
    recv_offset = np.cumsum(recv_count) - recv_count
    nr_recv_tot = np.sum(recv_count)

    recv_arrays = []
    for array in send_arrays:
        shape = list(array.shape)
        shape[0] = nr_recv_tot
        recv_arrays.append(np.empty_like(array, shape=shape))

    for sendbuf, recvbuf in zip(send_arrays, recv_arrays):
        if len(sendbuf.shape) == 1:
            psort.my_alltoallv(sendbuf, send_count, send_offset, recvbuf, recv_count, recv_offset, comm=comm)
        elif len(sendbuf.shape) == 2:
            ndims = sendbuf.shape[1]
            psort.my_alltoallv(
                sendbuf.ravel(),
                ndims * send_count,
                ndims * send_offset,
                recvbuf.ravel(),
                ndims * recv_count,
                ndims * recv_offset,
                comm=comm,
            )
        else:
            raise RuntimeError("Can only exchange arrays with 1 or 2 dimensions")

    return recv_arrays


def get_map_rotation_angles(fn):
    """
    Read the map rotation angles per shell from an hdf5 file.

    Returns a tuple of (latitude, longitude) in degrees.

    :param  fn: path to the .hdf5 file containing the rotation angles
    :type   fn: str
    """
    with h5py.File(fn, "r") as rotation_data:
        rot_val = rotation_data["shells"]
        latitude = (rot_val["phi"][:] * 180 / np.pi * unyt.deg).astype(np.float64)
        longitude = (rot_val["theta"][:] * 180 / np.pi * unyt.deg).astype(np.float64)

    return latitude, longitude


def rotate_cluster_coords(cluster_coords, map_rotator_object):
    """
    Rotate cluster 3D Cartesian comoving positions to match a sky.

    Rotation has already been applied to a HEALPix map via :func:`swiftlet.healpix_map_utils.rotate_map_fast` and each
    cluster's comoving distance from the observer is preserved.

    Returns the cluster positions in the rotated frame, with the same distances and rotated directions.

    :param  cluster_coords:     Cartesian comoving positions [Mpc] relative to the observer, shape (N, 3)
    :type   cluster_coords:     numpy.ndarray
    :param  map_rotator_object: the SAME Rotator instance returned by :func:`swiftlet.healpix_map_utils.rotate_map_fast`
                                for this shell/rotation.
                                Do not construct a new one from theta/phi independently.
    :type   map_rotator_object: healpy.rotator.Rotator
    """
    cluster_coords = np.atleast_2d(np.asarray(cluster_coords, dtype=float))
    distances = np.linalg.norm(cluster_coords, axis=1)

    rotated_coords = np.empty_like(cluster_coords)
    for i in range(cluster_coords.shape[0]):
        r = distances[i]
        if r == 0:
            rotated_coords[i] = cluster_coords[i]
            continue
        unit_vec = cluster_coords[i] / r
        rotated_unit_vec = map_rotator_object(*unit_vec)
        rotated_coords[i] = np.array(rotated_unit_vec) * r

    return rotated_coords


def read_soap_radius_and_mass(soap_fn, radius_prop, mass_prop, mass_unit_str, comm):
    """
    Read the radius and mass of the haloes of a SOAP catalogue, shared between the ranks of comm.

    Returns {radius_prop: radius [comoving Mpc], mass_prop: mass [mass_unit_str]}, of this rank's part of the catalogue.

    :param  soap_fn:        path of the SOAP catalogue
    :type   soap_fn:        str
    :param  radius_prop:    path to the radius property in the SOAP catalogue, e.g. 'SO/500_crit/SORadius'
    :type   radius_prop:    str
    :param  mass_prop:      path to the mass property in the SOAP catalogue, e.g. 'SO/500_crit/TotalMass'
    :type   mass_prop:      str
    :param  mass_unit_str:  units to convert the mass property to, e.g. 'Msun'
    :type   mass_unit_str:  str
    :param  comm:           MPI communicator
    :type   comm:           mpi4py.MPI.Comm
    """
    phdf5, _ = import_virgo_mpi()
    message(f"\treading soap file(s):\t{soap_fn}", comm)

    # collective multifile read of soap catalogues
    mf_soap = phdf5.MultiFile([soap_fn], comm=comm)

    # load soap dataset
    soap_data = mf_soap.read((radius_prop, mass_prop), read_attributes=True)

    # gathering of soap files
    if comm.Get_rank() == 0:
        with h5py.File(soap_fn, "r") as f:
            a = float(attr_scalar(f["SWIFT"]["Header"].attrs["Scale-factor"]))
    else:
        a = None

    a = comm.bcast(a)

    # store attrs
    radius_attrs = soap_data[radius_prop].attrs
    mass_attrs = soap_data[mass_prop].attrs

    # convert units for mass and radius
    soap_data[radius_prop] = phdf5.AttributeArray(
        unyt.unyt_array(soap_data[radius_prop], units_from_attributes(soap_data[radius_prop])).to_value("Mpc"),
        attrs=radius_attrs,
    )

    soap_data[mass_prop] = phdf5.AttributeArray(
        unyt.unyt_array(soap_data[mass_prop], units_from_attributes(soap_data[mass_prop])).to_value(mass_unit_str),
        attrs=mass_attrs,
    )

    # ensure radius is comoving
    radius_a_exponent = float(attr_scalar(radius_attrs["a-scale exponent"]))
    radius_physical = bool(attr_scalar(radius_attrs.get("Value stored as physical", 0)))

    if radius_physical:
        soap_data[radius_prop] = soap_data[radius_prop] / a
    else:
        soap_data[radius_prop] = soap_data[radius_prop] * a ** (radius_a_exponent - 1.0)

    return soap_data


def read_shell_halo_properties(
    halo_filenames, soap_filenames, snapshot_numbers, radius_prop, mass_prop, mass_unit_str, comm, soap_cache=None
):
    """
    MPI-parallel replacement for looping over each snapshot contributing to a shell.

    Per shell:

    1. read a shell's halo lightcone files in a single collective read
    2. Cross-reference each snapshot's SOAP file, within the same snapshot,
       for radius_prop and mass_prop via ``InputHalos/SOAPIndex``
    3. Convert the radius and mass properties from SOAP units to comoving Mpc and the given mass units

    Returns a dict of local per-halo arrays.

    :param  halo_filenames:     halo lightcone files contributing to the shell
    :type   halo_filenames:     list
    :param  soap_filenames:     SOAP catalogue files, one per snapshot
    :type   soap_filenames:     list
    :param  snapshot_numbers:   snapshot numbers of the SOAP catalogues
    :type   snapshot_numbers:   list or numpy.ndarray
    :param  radius_prop:        path to the radius property in the SOAP catalogue, e.g. 'SO/500_crit/SORadius'
    :type   radius_prop:        str
    :param  mass_prop:          path to the mass property in the SOAP catalogue, e.g. 'SO/500_crit/TotalMass'
    :type   mass_prop:          str
    :param  mass_unit_str:      units to convert the mass property to, e.g. 'Msun'
    :type   mass_unit_str:      str
    :param  comm:               MPI communicator
    :type   comm:               mpi4py.MPI.Comm
    :param  soap_cache:         {snapshot number: this rank's part of the converted SOAP radius and mass}, filled with
                                the snapshots read. If None, nothing is kept
    :type   soap_cache:         dict
    """
    comm_rank = comm.Get_rank()
    phdf5, psort = import_virgo_mpi()

    if soap_cache is None:
        soap_cache = {}

    # halo lightcone properties to read
    halo_lightcone_datasets = (
        "Lightcone/HaloCentre",
        "Lightcone/Redshift",
        "InputHalos/IsCentral",
        "Lightcone/SnapshotNumber",
        "InputHalos/SOAPIndex",
    )
    # collective multifile read of halo lightcones
    mf = phdf5.MultiFile(halo_filenames, comm=comm)

    # load halo lightcone dataset
    halo_data = mf.read(halo_lightcone_datasets, group="/", read_attributes=True)

    # number of halos
    nr_halos = len(halo_data["Lightcone/SnapshotNumber"])
    halo_data[radius_prop] = None
    halo_data[mass_prop] = None

    # Sort locally by snapshot number so each snapshot's halos are contiguous,
    # then find each present snapshot's slice
    order = np.argsort(halo_data["Lightcone/SnapshotNumber"])
    for name in halo_data:
        if halo_data[name] is not None:
            halo_data[name] = halo_data[name][order, ...]

    unique_snap, snap_offset, snap_count = np.unique(
        halo_data["Lightcone/SnapshotNumber"], return_index=True, return_counts=True
    )
    snap_slice = {int(us): (int(so), int(so) + int(sc)) for us, so, sc in zip(unique_snap, snap_offset, snap_count)}

    for snapnum, soap_fn in zip(snapshot_numbers, soap_filenames):
        i1, i2 = snap_slice.get(int(snapnum), (0, 0))

        if int(snapnum) in soap_cache:
            soap_data = soap_cache[int(snapnum)]  # read for the previous shell if stored in cache
        else:
            soap_data = read_soap_radius_and_mass(soap_fn, radius_prop, mass_prop, mass_unit_str, comm)
            soap_cache[int(snapnum)] = soap_data

        if halo_data[radius_prop] is None:
            halo_data[radius_prop] = phdf5.AttributeArray(
                -np.ones(nr_halos, dtype=soap_data[radius_prop].dtype), attrs=soap_data[radius_prop].attrs
            )
            halo_data[mass_prop] = phdf5.AttributeArray(
                -np.ones(nr_halos, dtype=soap_data[mass_prop].dtype), attrs=soap_data[mass_prop].attrs
            )

        ptr = halo_data["InputHalos/SOAPIndex"][i1:i2]
        assert np.all(ptr >= 0)  # All halos in the lightcone should be found in SOAP
        psort.fetch_elements(soap_data[radius_prop], ptr, result=halo_data[radius_prop][i1:i2], comm=comm)
        psort.fetch_elements(soap_data[mass_prop], ptr, result=halo_data[mass_prop][i1:i2], comm=comm)

    assert np.all(halo_data[radius_prop] >= 0)
    assert np.all(halo_data[mass_prop] >= 0)

    return halo_data


def distribute_pixels(comm, nside):
    """
    Verbatim copy of lightcone_io.smoothed_map.distribute_pixels that cannot be simply imported.

    Split the HEALPix pixels between ranks.

    Returns (nr_total_pixels, nr_local_pixels, local_offset, theta_boundary).

    :param  comm:   MPI communicator
    :type   comm:   mpi4py.MPI.Comm
    :param  nside:  nside of the map
    :type   nside:  int
    """
    comm_rank = comm.Get_rank()
    comm_size = comm.Get_size()

    nr_total_pixels = hp.pixelfunc.nside2npix(nside)
    nr_local_pixels = nr_total_pixels // comm_size
    local_offset = nr_local_pixels * comm_rank

    first_pixel = np.arange(comm_size, dtype=int) * nr_local_pixels
    last_pixel = first_pixel + nr_local_pixels - 1
    last_pixel[-1] = nr_total_pixels - 1
    nr_local_pixels = last_pixel[comm_rank] - first_pixel[comm_rank] + 1

    theta_boundary = np.ndarray(comm_size + 1, dtype=float)
    theta_boundary[0] = 0.0
    theta_boundary[-1] = np.pi
    for i in range(0, comm_size - 1):
        theta1, phi = hp.pixelfunc.pix2ang(nside, last_pixel[i])
        theta2, phi = hp.pixelfunc.pix2ang(nside, first_pixel[i + 1])
        theta_boundary[i + 1] = 0.5 * (theta1 + theta2)

    return nr_total_pixels, nr_local_pixels, local_offset, theta_boundary


def local_aperture_pixels(nside, cluster_coords, radius_mpc, local_offset, nr_local_pixels):
    """
    Find the pixels of each halo's aperture on a given rank's slice of the sky.

    global pixel indices [local_offset, local_offset + nr_local_pixels)

    Returns a list of the local pixel indices (from 0) in each halo's aperture, empty for a halo at the observer or
    whose aperture misses the slice. They are found once per halo and aperture, and used for every mass bin.

    :param  nside:              nside of the map
    :type   nside:              int
    :param  cluster_coords:     Cartesian comoving positions [Mpc] relative to the observer, shape (N, 3)
    :type   cluster_coords:     numpy.ndarray
    :param  radius_mpc:         comoving aperture radius [Mpc] for each halo, or a single radius for all haloes
    :type   radius_mpc:         float or numpy.ndarray
    :param  local_offset:       global index of the first pixel on this rank
    :type   local_offset:       int
    :param  nr_local_pixels:    number of pixels on this rank
    :type   nr_local_pixels:    int
    """
    cluster_coords = np.atleast_2d(np.asarray(cluster_coords, dtype=float))
    n_clusters = cluster_coords.shape[0] if cluster_coords.size else 0

    radius_mpc = np.atleast_1d(np.asarray(radius_mpc, dtype=float))
    if radius_mpc.size == 1 and n_clusters > 1:
        radius_mpc = np.full(n_clusters, radius_mpc[0])
    elif radius_mpc.size not in (0, n_clusters):
        raise ValueError(f"radius_mpc must be a scalar or have length {n_clusters}, got length {radius_mpc.size}")

    distances = np.linalg.norm(cluster_coords, axis=1) if n_clusters else np.zeros(0)
    pixels = []

    for i in range(n_clusters):
        r = distances[i]
        if r == 0:
            pixels.append(np.zeros(0, dtype=np.int64))
            continue
        half_angle = np.arctan(radius_mpc[i] / r)
        disc_pixels = hp.query_disc(nside, cluster_coords[i] / r, half_angle)

        local_idx = disc_pixels - local_offset
        pixels.append(local_idx[(local_idx >= 0) & (local_idx < nr_local_pixels)])

    return pixels


def mask_cluster_apertures_local(nside, cluster_coords, radius_mpc, local_offset, nr_local_pixels):
    """
    Stamp each halo's aperture onto only a given rank's slice of the sky.

    global pixel indices [local_offset, local_offset + nr_local_pixels)

    Returns the local mask, 0 inside a halo aperture and 1 otherwise, as numpy.uint8 values. If zero haloes on rank,
    returns an all 1's mask.

    :param  nside:              nside of the map
    :type   nside:              int
    :param  cluster_coords:     Cartesian comoving positions [Mpc] relative to the observer, shape (N, 3)
    :type   cluster_coords:     numpy.ndarray
    :param  radius_mpc:         comoving aperture radius [Mpc] for each halo, or a single radius for all haloes
    :type   radius_mpc:         float or numpy.ndarray
    :param  local_offset:       global index of the first pixel on this rank
    :type   local_offset:       int
    :param  nr_local_pixels:    number of pixels on this rank
    :type   nr_local_pixels:    int
    """
    pixels = local_aperture_pixels(nside, cluster_coords, radius_mpc, local_offset, nr_local_pixels)
    local_mask = np.ones(nr_local_pixels, dtype=np.uint8)
    keep = np.ones(len(pixels), dtype=bool)
    chosen = [pixels[i] for i in np.flatnonzero(keep)]

    if chosen:
        local_mask[np.concatenate(chosen)] = 0

    return local_mask


def route_halos_to_pixel_owners(theta_boundary, cluster_coords, radius_mpc, extra_arrays, comm):
    """
    Determine which rank(s) each halo's angular aperture could reach and send the halo to them.

    Returns (recv_coords, recv_radius, recv_extra_arrays): this rank's own halos plus every halo
    forwarded to it by other ranks whose aperture reaches this rank's band.

    :param  theta_boundary: theta boundaries of each rank's band of pixels, from distribute_pixels
    :type   theta_boundary: numpy.ndarray
    :param  cluster_coords: comoving positions, shape (N, 3), of this rank's local halos only
    :type   cluster_coords: numpy.ndarray
    :param  radius_mpc:     comoving aperture radius, shape (N,), for each halo.
    :type   radius_mpc:     numpy.ndarray
    :param  extra_arrays:   additional 1D/2D per-halo arrays to carry
    :type   extra_arrays:   list
    :param  comm:           MPI communicator
    :type   comm:           mpi4py.MPI.Comm
    """
    comm_size = comm.Get_size()
    n = cluster_coords.shape[0]

    r = np.linalg.norm(cluster_coords, axis=1)
    safe_r = np.where(r == 0, 1.0, r)
    theta, phi = hp.pixelfunc.vec2ang(cluster_coords)
    half_angle = np.arctan(radius_mpc / safe_r)

    theta_min = np.clip(theta - half_angle, 0.0, np.pi)
    theta_max = np.clip(theta + half_angle, 0.0, np.pi)

    first_rank = np.clip(np.searchsorted(theta_boundary, theta_min, side="left") - 1, 0, comm_size - 1)
    last_rank = np.clip(np.searchsorted(theta_boundary, theta_max, side="right") - 1, 0, comm_size - 1)
    assert np.all(theta_boundary[first_rank] <= theta_min)
    assert np.all(theta_boundary[last_rank + 1] >= theta_max)

    nr_copies = last_rank - first_rank + 1
    assert np.all(nr_copies >= 1) & np.all(nr_copies <= comm_size)

    index = np.repeat(np.arange(n, dtype=int), nr_copies)
    offset = np.cumsum(nr_copies) - nr_copies
    dest = -np.ones(np.sum(nr_copies), dtype=int)
    for fr, nc, off in zip(first_rank, nr_copies, offset):
        dest[off : off + nc] = np.arange(fr, fr + nc, dtype=int)
    assert np.all(dest >= 0) & np.all(dest < comm_size)

    arrays_to_send = [cluster_coords[index, :], radius_mpc[index]] + [a[index, ...] for a in extra_arrays]
    recv = exchange_particles(dest, arrays_to_send, comm)
    recv_coords, recv_radius = recv[0], recv[1]
    recv_extra = recv[2:]
    return recv_coords, recv_radius, recv_extra


_UNSET = object()


def write_binary_masks(
    simulation,
    halo_cat_format,
    mass_property,
    radius_property,
    nshell,
    nside,
    latitudes,
    longitudes,
    lightcone_numbers,
    mask_filename,
    output_dir,
    comm,
    bin_method="both",
    mass_units="Msun",
    log_mass_bin_range=None,
    log_mass_bin_width=None,
    scale_radius=None,
    hdf5_dset_kwargs=_UNSET,
    shell_redshift_file=None,
):
    """
    Write binary halo masks per shell to a .hdf5 file.

    :param  simulation:         the Simulation the halo lightcones were made from. Its SOAP catalogues, output
                                list and box size are used (give other paths with Simulation.with_paths)
    :type   simulation:         swiftlet.simulation_suites.Simulation
    :param  halo_cat_format:    formatted path to the halo lightcone files, with {lightcone_nr} and {snap_nr} fields
    :type   halo_cat_format:    str
    :param  mass_property:      path to SOAP catalogue values to use for the selection of haloes on the sky
                                e.g. 'SO/500_crit/TotalMass' for M500c
    :type   mass_property:      str
    :param  radius_property:    path to values to use as the radius of each halo in the SOAP catalogue
                                e.g. 'SO/500_crit/SORadius' for R500c
    :type   radius_property:    str
    :param  nshell:             number of shells to make masks for
    :type   nshell:             int
    :param  nside:              nside of the masks
    :type   nside:              int
    :param  latitudes:          latitude rotation angle per shell, applied to the halo positions
                                (units of deg or equivalent)
    :type   latitudes:          numpy.ndarray or unyt.array.unyt_array
    :param  longitudes:         longitude rotation angle per shell, applied to the halo positions
                                (units of deg or equivalent)
    :type   longitudes:         numpy.ndarray or unyt.array.unyt_array
    :param  lightcone_numbers:  lightcone numbers to make masks for
    :type   lightcone_numbers:  list
    :param  mask_filename:      name of the output mask file, prefixed with the lightcone number and bin method
    :type   mask_filename:      str
    :param  output_dir:         directory to write the masks to
    :type   output_dir:         str
    :param  comm:               MPI communicator
    :type   comm:               mpi4py.MPI.Comm
    :param  bin_method:         selects which mass-bin definition(s) to build masks with:

                                - 'discrete': M1 < log10(M) <= M2, where M1 and M2 are the edges of the mass bin
                                - 'cumulative': M1 < log10(M) <= Mmax, where Mmax is the maximum of
                                  log_mass_bin_range
                                - 'both': make 2 sets of masks, one for each bin method
    :type   bin_method:         str
    :param  mass_units:         units of the mass property given. Default is solar masses 'Msun'
    :type   mass_units:         str
    :param  log_mass_bin_range: log10 min and max values of the mass_property to bin haloes by.
                                If None, then use default range of 12-16
    :type   log_mass_bin_range: tuple
    :param  log_mass_bin_width: log10 width of the log10 mass bins. If None, then default is 0.5
    :type   log_mass_bin_width: float
    :param  scale_radius:       coefficients to scale the given radius property by when drawing apertures about
                                each halo. If None, then assume coefficients of 0.2, 0.5, 1.0, 2.0 and 5.0
    :type   scale_radius:       list or numpy.ndarray
    :param  hdf5_dset_kwargs:   keyword arguments passed to h5py create_dataset.
                                If not given, use gzip compression level 9 with shuffle. If None, no compression
    :type   hdf5_dset_kwargs:   dict
    :param  shell_redshift_file:    path of the file of the shells' redshift ranges (a row of minimum and maximum
                                    redshift per shell, comma separated). If None, FLAMINGO's file for the box size
                                    of the simulation in halo_cat_format ("L1" for L1000 boxes, "L2p8" for L2800)
    :type   shell_redshift_file:   str
    """
    # MPI and parallel HDF5 are needed: stop here, saying what is missing, before anything is read
    check_mpi(comm)
    comm_rank = comm.Get_rank()
    comm_size = comm.Get_size()

    # only allow simulations with data stored locally on disk, no remote reading.
    if not isinstance(simulation, Simulation):
        raise TypeError(
            f"write_binary_masks takes a swiftlet.Simulation, not {type(simulation).__name__}: e.g. "
            'Simulation.from_label("L1000N1800", "HYDRO_FIDUCIAL")'
        )
    if simulation.remote is not None:
        raise ValueError("write_binary_masks reads the halo lightcones and SOAP catalogues on disk, not remotely")

    # check the binning method is allowed
    if bin_method not in ("discrete", "cumulative", "both"):
        raise ValueError(f"bin_method must be 'discrete', 'cumulative', or 'both', got {bin_method!r}")

    # the halo lightcones, in the simulation's directory unless their path is absolute
    halo_cat_format = os.path.join(simulation.directory, halo_cat_format)

    # the output redshift of each snapshot, to find the snapshots of each shell
    snapshot_redshifts = output_redshifts(simulation)

    # the rotation of each shell, in degrees: plain numbers are degrees
    if hasattr(latitudes, "units"):
        latitudes = unyt.unyt_array(latitudes).to("deg")
    else:
        latitudes = unyt.unyt_array(np.asarray(latitudes, dtype=float), "deg")

    if hasattr(longitudes, "units"):
        longitudes = unyt.unyt_array(longitudes).to("deg")
    else:
        longitudes = unyt.unyt_array(np.asarray(longitudes, dtype=float), "deg")

    if hdf5_dset_kwargs is _UNSET:
        hdf5_dset_kwargs = {
            "compression": "gzip",
            "compression_opts": 6,
            "shuffle": True,
        }
    elif hdf5_dset_kwargs is None:
        hdf5_dset_kwargs = {}

    mass_unit_str = mass_units

    def radius_values(r_soap, scale_radius=None):
        if scale_radius is None:
            r_modify = np.array([0.2, 0.5, 1.0, 2.0, 5.0])
        else:
            r_modify = np.asarray(scale_radius)

        return r_soap[:, None] * r_modify[None, :]

    def discrete_mass_bins(mass_bin_range=None, mass_bin_width=None):
        if mass_bin_range is None:
            mass_bin_range = (12, 16)
        if mass_bin_width is None:
            mass_bin_width = 0.5
        lo = float(mass_bin_range[0])
        hi = float(mass_bin_range[1])
        dm = float(mass_bin_width)

        return np.vstack((np.arange(lo, hi, dm), np.arange(lo + dm, hi + dm, dm))).T

    def cumulative_mass_bins(mass_bin_range=None, mass_bin_width=None):
        if mass_bin_range is None:
            mass_bin_range = (12, 16)
        if mass_bin_width is None:
            mass_bin_width = 0.5
        lo = float(mass_bin_range[0])
        hi = float(mass_bin_range[1])
        dm = float(mass_bin_width)
        low = np.arange(lo, hi, dm)
        high = np.full_like(low, hi)
        return np.vstack((low, high)).T

    # (method_name, log_mass_bins, output_filename_prefix) for every bin

    # method this call is asked to build
    method_specs = []
    if bin_method in ("discrete", "both"):
        method_specs.append(("discrete", discrete_mass_bins(log_mass_bin_range, log_mass_bin_width), "discrete_"))
    if bin_method in ("cumulative", "both"):
        method_specs.append(("cumulative", cumulative_mass_bins(log_mass_bin_range, log_mass_bin_width), "cumulative_"))

    radius_scalings = radius_values(np.ones(1), scale_radius).flatten()
    n_radius = len(radius_scalings)

    max_radius_scaling = float(np.max(radius_scalings))

    # this rank's part of the radius and mass of the SOAP catalogue of each snapshot read for the last shell, kept
    # for the next shell, which shares some of its snapshots
    soap_cache = {}

    # Pixel decomposition
    nr_total_pixels, nr_local_pixels, local_offset, theta_boundary = distribute_pixels(comm, nside)
    assert nr_total_pixels == hp.nside2npix(nside)

    assert nr_local_pixels > 0, f"rank {comm_rank} has 0 local pixels (nside={nside}, comm_size={comm_size})"

    # Chunk boundaries aligned to per-rank pixel range.
    #'chunk_pixels' is the number of pixels on every rank, except the last.
    chunk_pixels = max(1, nr_total_pixels // comm_size)

    for lightcone_nr in lightcone_numbers:
        if comm_rank == 0:
            # Create directory and read redshifts on rank 0 before broadcasting
            directory_path = Path(output_dir)
            directory_path.mkdir(parents=True, exist_ok=True)

            # use boxsize and resolution to get the redshift shells of the simulation
            if shell_redshift_file is None:
                shell_redshift_file = flamingo_shell_redshift_file(flamingo_shell_redshift_box(simulation.box_res))
            redshifts = np.atleast_2d(np.loadtxt(shell_redshift_file, delimiter=","))[:nshell]

        else:
            redshifts = None
        redshifts = comm.bcast(redshifts)

        # sanity check number of redshift shells
        if len(redshifts) < nshell:
            raise ValueError(f"nshell is {nshell}, but the shell redshift file has only {len(redshifts)} shells")

        # With mpio driver, open files, create groups and write datasets + attributes on every rank.
        with ExitStack() as stack:  # use stack as safety net
            outfiles = {}
            MASKS = {}
            for method_name, log_mass_bins, prefix in method_specs:
                n_mass = np.shape(log_mass_bins)[0]
                output_filename = output_dir + f"/lightcone{lightcone_nr}." + prefix + mask_filename
                message(output_dir, comm)
                message(
                    f"lightcone:\t{lightcone_nr}\nbinning:\t{method_name}\nwriting to outputfile:\t{output_filename}",
                    comm,
                )

                # build output on each rank
                outfile = stack.enter_context(h5py.File(output_filename, "w", driver="mpio", comm=comm))
                outfiles[method_name] = outfile

                # store mask metadata
                meta_data = outfile.create_group("metadata")
                meta_data.attrs["shells"] = np.arange(0, nshell, 1)
                meta_data.attrs["redshift_range"] = redshifts  # the redshift range of each shell
                meta_data.attrs["nside"] = [nside]
                meta_data.attrs["log_mass_bins"] = log_mass_bins
                meta_data.attrs["radius_coef"] = radius_scalings
                meta_data.attrs["mass_property"] = [mass_property]
                meta_data.attrs["mass_units"] = [mass_unit_str]
                meta_data.attrs["radius_property"] = [radius_property]
                meta_data.attrs["bin_method"] = [method_name]

                mask_data = outfile.create_group("mask")

                comm.barrier()  # collect ranks after building output and meta data

                MASK = {}
                for ri in range(n_radius):
                    for mj in range(n_mass):
                        mask_str = f"R{ri:d}_M{mj:d}"  # name of mask based on bin indices
                        MASK[mask_str] = mask_data.create_dataset(
                            mask_str,
                            shape=(nshell, nr_total_pixels),
                            dtype=np.uint8,  # 0 or 1: one byte per pixel
                            chunks=(1, chunk_pixels),
                            **hdf5_dset_kwargs,
                        )
                MASKS[method_name] = MASK

            for shell_nr in range(nshell):
                message(f"\tloading haloes in shell {shell_nr}...", comm)
                zmin = redshifts[shell_nr, 0]
                zmax = redshifts[shell_nr, 1]

                # add a 0.025 redshift buffer to each end to ensure complete overlap of haloes with selected lightcone
                # and not below redshift 0, for the first shell.
                snapshot_numbers = snapshots_in_range(snapshot_redshifts, (max(zmin - 0.025, 0.0), zmax + 0.025))[::-1]

                message(
                    (
                        f"\tredshift range:\t{zmin:.3f}-{zmax:.3f}, "
                        f"snapshot numbers:\t{snapshot_numbers[0]}-{snapshot_numbers[-1]}"
                    ),
                    comm,
                )
                comm.barrier()  # collect ranks after establishing shell redshifts

                # generate list of halo lightcone and soap catalogue filenames from snapshot numbers
                halo_filenames = [
                    halo_cat_format.format(lightcone_nr=lightcone_nr, snap_nr=ii) for ii in snapshot_numbers
                ]
                soap_filenames = [simulation.soap_file(ii) for ii in snapshot_numbers]

                # keep only the SOAP catalogues of the last shell used
                for snap_nr in [snap_nr for snap_nr in soap_cache if snap_nr not in set(map(int, snapshot_numbers))]:
                    del soap_cache[snap_nr]

                # shared reading of all catalogues for this shell
                halo_data = read_shell_halo_properties(
                    halo_filenames,
                    soap_filenames,
                    snapshot_numbers,
                    radius_property,
                    mass_property,
                    mass_unit_str,
                    comm,
                    soap_cache=soap_cache,
                )

                # get local redshifts and central masks
                local_redshift = np.asarray(halo_data["Lightcone/Redshift"])

                # if SO properties use centrals only
                if ("SO/" in mass_property) or ("SO/" in radius_property):
                    message("SO property detected, using centrals only in redshift range", comm)
                    local_central = np.asarray(halo_data["InputHalos/IsCentral"])
                else:
                    message("no SO property detected, using all haloes in redshift range", comm)
                    local_central = np.ones(len(halo_data["Lightcone/Redshift"]), dtype=int)
                m_redshift = (local_redshift >= zmin) & (local_redshift <= zmax) & (local_central == 1)

                shell_total = comm.allreduce(len(m_redshift))
                shell_kept = comm.allreduce(int(np.sum(m_redshift)))
                message(f"shell:\t{shell_nr}, keep:\t{shell_kept}/{shell_total}", comm)

                if shell_kept == 0:
                    # No kept halos anywhere in this shell so skip the
                    # rotation, routing and mass-bin work
                    ones = np.ones(nr_local_pixels, dtype=np.uint8)

                    for method_name, log_mass_bins, _prefix in method_specs:
                        n_mass = np.shape(log_mass_bins)[0]
                        MASK = MASKS[method_name]
                        for ri in range(n_radius):
                            for mj in range(n_mass):
                                mask_str = f"R{ri:d}_M{mj:d}"
                                with MASK[mask_str].collective:
                                    MASK[mask_str][shell_nr, local_offset : local_offset + nr_local_pixels] = ones
                    continue

                # store local halo centres on the sky
                local_centre = np.asarray(halo_data["Lightcone/HaloCentre"])[m_redshift]
                local_radius_1d = np.asarray(halo_data[radius_property])[m_redshift]
                local_mass = np.asarray(halo_data[mass_property])[m_redshift]

                # if no need to rotate coordinates on the sky then skip this step, i.e., theta==phi==0
                if latitudes[shell_nr] == 0 and longitudes[shell_nr] == 0:
                    map_rotator_object = None
                else:
                    # rotate halo coords on the sky the same as done when rotating maps for integrated lightcones.
                    map_rotator_object = hp.Rotator(
                        rot=[latitudes[shell_nr].to_value(unyt.deg), longitudes[shell_nr].to_value(unyt.deg)],
                        inv=True,
                        deg=True,
                    )
                if map_rotator_object is not None and local_centre.shape[0] > 0:
                    local_centre = rotate_cluster_coords(local_centre, map_rotator_object)

                # send each halo, once, to the ranks its largest aperture reaches. Every smaller aperture is within this
                # so the same haloes are used for every radius
                recv_coords, _, (recv_radius_1d, recv_mass) = route_halos_to_pixel_owners(
                    theta_boundary,
                    local_centre,
                    local_radius_1d * max_radius_scaling,
                    [local_radius_1d, local_mass],
                    comm,
                )

                # get the haloes of each mass bin of each bin method
                # transform bin edges from log10 to real
                in_mass_bin = {
                    method_name: [
                        (recv_mass > 10 ** log_mass_bins[mj][0]) & (recv_mass <= 10 ** log_mass_bins[mj][1])
                        for mj in range(np.shape(log_mass_bins)[0])
                    ]
                    for method_name, log_mass_bins, _prefix in method_specs
                }

                # iterate through radii to draw apertures
                for ri in range(n_radius):
                    # the pixels of each halo's aperture on this rank, found once for every mass bin and bin method
                    pixels = local_aperture_pixels(
                        nside, recv_coords, recv_radius_1d * radius_scalings[ri], local_offset, nr_local_pixels
                    )
                    # iterate through mass bins per bin method
                    for method_name, _log_mass_bins, _prefix in method_specs:
                        MASK = MASKS[method_name]
                        for mj, m_mass in enumerate(in_mass_bin[method_name]):
                            mask_str = f"R{ri:d}_M{mj:d}"  # output mask name

                            # local mask for haloes in redshift range and mass bin
                            local_mask = np.ones(nr_local_pixels, dtype=np.uint8)
                            chosen = [pixels[i] for i in np.flatnonzero(m_mass)]
                            if chosen:
                                local_mask[np.concatenate(chosen)] = 0

                            # Each rank writes into the same collective dataset
                            with MASK[mask_str].collective:
                                MASK[mask_str][shell_nr, local_offset : local_offset + nr_local_pixels] = local_mask

                    rank_message(
                        (
                            f"lightcone {lightcone_nr},\t{ri + 1:d}/{n_radius:d} masks "
                            f"completed [radius < {radius_scalings[ri]} {radius_property}]"
                        ),
                        comm,
                    )

                comm.barrier()  # use barrier to collect ranks per shell iteration

            rank_message(f"Completed {mass_property} masks for lightcone {lightcone_nr} shells 0 - {nshell}", comm)
