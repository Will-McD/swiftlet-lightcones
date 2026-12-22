#!/bin/env python
"""
Import mpi4py and virgodc only when it is used, MPI is optional.

Build lightcones in serial without installing MPI. MPI is optionally installed with
``pip install "swiftlet-lightcones[mpi]"``, which adds mpi4py and virgodc to share the work between MPI ranks. The
package imports mpi4py and virgo.mpi only when an MPI communicator is given (``comm=``), or when the program already
runs with MPI or was started by an MPI launcher (mpiexec, mpirun or srun).
"""

import os
import sys
import numpy as np

# no public names: what is here is used by the rest of the package
__all__ = []

# message to users when they want MPI support or try to use MPI methods without it being installed.
MPI_INSTALL_HINT = (
    'MPI support needs mpi4py and virgodc: install them with pip install "swiftlet-lightcones[mpi]" (or, from the '
    'repository, pip install -e ".[mpi]"). mpi4py also needs an MPI library, e.g. pip install mpich, or a cluster\'s '
    "own MPI module"
)

# set by the launchers of MPI programs: Open MPI, MPICH and Intel MPI (PMI), and PMIx (e.g. Slurm's srun)
MPI_LAUNCHER_VARIABLES = ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK")

# the most elements of an array sent in one MPI message below MPI's limit of 2^31 - 1 elements
MAX_MESSAGE_ELEMENTS = 2**26


def import_mpi():
    """
    Import mpi4py's MPI.

    Give users a hint on how to install it if it is missing.

    Returns the mpi4py.MPI module.
    """
    try:
        from mpi4py import MPI
    except ImportError as error:
        raise ImportError(MPI_INSTALL_HINT) from error
    return MPI


def import_virgo_mpi():
    """
    Import virgo.mpi's parallel HDF5 and parallel sort modules used by SWIFTLET.

    Give users a hint on how to install them if they are missing.

    Returns (virgo.mpi.parallel_hdf5, virgo.mpi.parallel_sort).
    """
    try:
        import virgo.mpi.parallel_hdf5 as phdf5
        import virgo.mpi.parallel_sort as psort
    except ImportError as error:
        raise ImportError(MPI_INSTALL_HINT) from error
    return phdf5, psort


def world_comm():
    """
    Returns MPI.COMM_WORLD if the program runs with MPI, otherwise None.

    The program runs with MPI if it has imported mpi4py, or it was started by an MPI launcher and mpi4py is installed.
    """
    # if not mpi4py then only allow serial otherwise return mpi4py module
    if "mpi4py.MPI" in sys.modules:
        return sys.modules["mpi4py.MPI"].COMM_WORLD
    # if not MPI supported launcher then only allow serial by returning None
    if not any(name in os.environ for name in MPI_LAUNCHER_VARIABLES):
        return None
    try:
        # try import mpi4py
        from mpi4py import MPI

    except ImportError:
        return None

    # if all passed then return MPI communicator
    return MPI.COMM_WORLD


def world_rank():
    """Returns the rank of this process in MPI.COMM_WORLD, 0 for a serial program."""
    world = world_comm()
    return 0 if world is None else world.Get_rank()


def world_size():
    """Returns the number of ranks in MPI.COMM_WORLD, 1 for a serial program."""
    world = world_comm()
    return 1 if world is None else world.Get_size()


def native_endian(arr):
    """
    Convert an array to native byte order.

    :param  arr:    array to convert
    :type   arr:    numpy.ndarray
    """
    return arr.astype(arr.dtype.newbyteorder("="))


def exchange_particles(part_dest, arrays, comm):
    """
    Send each element of the arrays to its destination rank, as lightcone_io.smoothed_map.exchange_particles does
    (which can't be imported without MPI).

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


def send_array(array, dest, comm):
    """
    Send a numpy array of any size to another rank, in messages of at most MAX_MESSAGE_ELEMENTS elements.

    :param  array:  the array
    :type   array:  numpy.ndarray
    :param  dest:   the rank receiving it (with receive_array)
    :type   dest:   int
    :param  comm:   MPI communicator
    :type   comm:   mpi4py.MPI.Comm
    """
    array = native_endian(np.ascontiguousarray(array))
    comm.send((array.shape, array.dtype.str), dest=dest)
    flat = array.reshape(-1)
    for start in range(0, flat.size, MAX_MESSAGE_ELEMENTS):
        comm.Send(flat[start : start + MAX_MESSAGE_ELEMENTS], dest=dest)


def receive_array(source, comm):
    """
    Returns a numpy array sent by send_array from another rank.

    :param  source: the rank sending it
    :type   source: int
    :param  comm:   MPI communicator
    :type   comm:   mpi4py.MPI.Comm
    """
    shape, dtype = comm.recv(source=source)
    array = np.empty(shape, dtype=dtype)
    flat = array.reshape(-1)
    for start in range(0, flat.size, MAX_MESSAGE_ELEMENTS):
        comm.Recv(flat[start : start + MAX_MESSAGE_ELEMENTS], source=source)
    return array
