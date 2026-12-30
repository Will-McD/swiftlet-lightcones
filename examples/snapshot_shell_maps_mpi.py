#!/bin/env python
"""
Make maps of lightcone shells split across MPI ranks, with each rank filling and writing its own part of each map.
With --file_per node, the ranks of each node share one file instead, written by the node's first rank, so a shell has as
many files as nodes. 

This example script makes three lightcones of the FLAMINGO L1_m10 fiducial simulation, each mapped in redshift shells 
between --z_edges:

- an all-sky lightcone on HEALPix maps, each rank an equal range of pixels (the files read by lightcone_io too)::

      <output_dir>/lightcone_allsky_shells/shell_<n>/lightcone_allsky.shell_<n>.<rank>.hdf5

- partial HEALPix maps of a square beam at a high nside, each rank holding the pixels the particles reach in its range
- the same beam on a gnomonic grid, each rank a band of columns, written as two files per rank (filled one per pass,
  holding half of its band at a time), or one file per node

A virtual hdf5 file is written on rank 0 to link each shells files together, this file is then read back in the maps are
plotted. 

How this works with MPI:

- Each rank reads its share of the snapshot files(shell_pieces with comm=) and sends each particle to the ranks that 
  hold the part of the map those particles reach (within the particles search radius). 
- Each rank adds the particles it receives to its own part of the map, and writes it as its own file for the given 
  lightcone redshift shell. 
- SWIFTLET's numba deposit runs on SWIFTLET_MAX_THREADS threads on each rank.

"""

import argparse
from functools import partial
from itertools import pairwise
from pathlib import Path

import numpy as np
from mpi4py import MPI
from swiftlet.lightcone_map_files import read_shell_map, write_shell_from_pieces, write_virtual_shell_file
from swiftlet.lightcone_maps import shell_pieces
from swiftlet.map_geometry import GnomonicGeometry, HealpixGeometry
from swiftlet.simulation_suites import Simulation
from swiftlet.snapshot_lightcone import SnapshotAllSky, SnapshotSquareBeam

comm = MPI.COMM_WORLD


def message(m):
    """
    Print a message on rank 0 only.

    :param  m:  message to print
    :type   m:  str
    """
    if comm.Get_rank() == 0:
        print(m, flush=True)


def mass(particle_data, ptype):
    """
    Returns the value each particle adds to the map: its mass.

    :param  particle_data:  the particles' properties
    :type   particle_data:  dict
    :param  ptype:          the particle type
    :type   ptype:          str
    """
    return particle_data["Masses"]


# the maps of each particle type: 
MAPS = {
    "PartType0": (["Masses", "SmoothingLengths"], True, {"GasMass": mass}),
    "PartType1": (["Masses"], False, {"DarkMatterMass": mass}),
}


def write_maps(lightcone, geometry, basename, args, nr_files=None, make_all_sky=True):
    """
    Fill and write the maps of every redshift shell of a lightcone on each MPI rank. 

    Rank 0 writes a virtual hdf5 file to link together all files from a given lightcone redshift shell. 

    :param  lightcone:      the lightcone, the same on every rank
    :type   lightcone:      swiftlet.snapshot_lightcone.SnapshotLightcone
    :param  geometry:       the whole maps' pixels
    :type   geometry:       HealpixGeometry or GnomonicGeometry
    :param  basename:       name of the lightcone in the file names
    :type   basename:       str
    :param  args:           the command line arguments
    :type   args:           argparse.Namespace
    :param  nr_files:       files of each shell, a multiple of the number of ranks. If None, one per rank or node
    :type   nr_files:       int or tuple of int
    :param  make_all_sky:   If False, partial HEALPix maps
    :type   make_all_sky:   bool
    """
    for shell_nr, z_range in enumerate(pairwise(args.z_edges)):
        for ptype, (properties, smooth, value_functions) in MAPS.items():
            # this rank's share of the redshift shell's files
            pieces = partial(
                shell_pieces,
                lightcone,
                z_range,
                ptype,
                properties,
                max_particles_per_read=args.max_particles_per_read,
                comm=comm,
            )
            nr = write_shell_from_pieces(
                pieces,
                geometry,
                ptype,
                value_functions,
                args.output_dir,
                basename,
                shell_nr,
                nr_files=nr_files,
                kernel=args.kernel,  # None: the simulation's, read from its snapshots
                simulation=lightcone.simulation,  # its kernel, and its cosmology for the shell's comoving radii
                smooth=smooth,
                overwrite=True,  # replace the maps if the example is run again
                make_all_sky=make_all_sky,
                comm=comm,
                file_per=args.file_per,  # "rank": the ranks' files, or "node": one file per node
            )
            message(f"{basename} shell {shell_nr} ({z_range[0]} < z < {z_range[1]}): {nr} {ptype} particles")
        if comm.Get_rank() == 0:
            write_virtual_shell_file(args.output_dir, basename, shell_nr)
        comm.Barrier()  # the virtual file written before any rank goes on


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Maps of lightcone shells made on MPI ranks.")
    parser.add_argument("--box_res", default="L1000N0900", help="box size and resolution label (L1_m10)")
    parser.add_argument("--sim_name", default="HYDRO_FIDUCIAL", help="name of the simulation")
    parser.add_argument(
        "--z_edges", type=float, nargs="+", default=[0.0, 0.05, 0.1], help="redshifts of the shells' edges"
    )
    parser.add_argument("--nside", type=int, default=2048, help="HEALPix resolution of the all-sky maps")
    parser.add_argument("--beam_nside", type=int, default=16384, help="HEALPix resolution of the beam's partial maps")
    parser.add_argument("--beam_vector", type=float, nargs=3, default=[1.0, 2.0, 3.0], help="direction of the beam")
    parser.add_argument("--side_deg", type=float, default=5.0, help="side [deg] of the square beam")
    parser.add_argument("--pixel_size_deg", type=float, default=0.002, help="width [deg] of the gnomonic pixels")
    parser.add_argument(
        "--max_particles_per_read", type=int, default=10_000_000, help="the most particles read at once"
    )
    parser.add_argument("--kernel", default=None, help="SPH kernel, e.g. wendland_c2 (default: the simulation's)")
    parser.add_argument(
        "--file_per", default="rank", choices=["rank", "node"], help="files of each shell: one per rank, or per node"
    )
    parser.add_argument("--output_dir", default="./example_outputs/shell_maps_mpi", help="output directory")
    args = parser.parse_args()

    if comm.Get_rank() == 0:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    
    comm.Barrier()
    
    simulation = Simulation.from_label(args.box_res, args.sim_name)
    message(f"{simulation.box_res}/{simulation.name} on {comm.Get_size()} MPI ranks")

    all_sky = SnapshotAllSky(simulation, orientation_lock="cube", verbose=0)
    write_maps(all_sky, HealpixGeometry(args.nside), "lightcone_allsky", args)

    beam = SnapshotSquareBeam(
        simulation, beam_vector=args.beam_vector, ang_side_length_deg=args.side_deg, orientation_lock="cube", verbose=0
    )
    
    write_maps(beam, HealpixGeometry(args.beam_nside), "lightcone_beam_partial", args, make_all_sky=False)
    
    # e.g. 2500 x 2500 pixels for 5 deg and 0.002 deg: two files per rank, each a band of columns
    grid = GnomonicGeometry.from_metadata(beam.lightcone_metadata(), pixel_size_deg=args.pixel_size_deg)

    # two files per rank, filled one per pass; one file per node in one pass with --file_per node
    nr_files = (2 * comm.Get_size(), 1) if args.file_per == "rank" else None
    write_maps(beam, grid, "lightcone_beam_gnomonic", args, nr_files=nr_files)

    if comm.Get_rank() == 0:
        for basename in ("lightcone_allsky", "lightcone_beam_partial", "lightcone_beam_gnomonic"):
            for shell_nr in range(len(args.z_edges) - 1):
                for name in ("GasMass", "DarkMatterMass"):
                    read = read_shell_map(args.output_dir, basename, shell_nr, name)
                    total = np.nansum(read.values)  # NaN: pixels of a gnomonic map no file covers (none here)
                    print(f"{basename} shell {shell_nr} {name}: {read.geometry!r}, total {total:.4g} {read.units}")
    