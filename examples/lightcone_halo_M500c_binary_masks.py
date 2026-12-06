#!/bin/env python
"""
For the L1_M9 HYDRO_FIDCUIAL FLAMINGO simulation create a binary mask for a full-sky map, where all pixels
within R500c of a haloes centre of mass are masked out.
"""

import argparse
import numpy as np
from swiftlet import Simulation
from swiftlet.mask_halos import write_binary_masks

# rotation angles (in radians) for the (1000 Mpc)^3 flamingo simulations,
# as given by https://dataweb.cosma.dur.ac.uk:8443/flamingo/lightcones/integrated_lightcones.html
ROTATIONS_L1 = np.array(
    [
        [
            0.0,
            0.0,
            3.26757547,
            3.26757547,
            3.26757547,
            1.51289711,
            1.51289711,
            3.13885639,
            3.13885639,
            3.13885639,
            2.17061318,
            2.17061318,
            2.17061318,
            2.17061318,
            4.59420579,
            4.59420579,
            4.59420579,
            1.14273623,
            1.14273623,
            1.14273623,
            1.14273623,
            2.02717201,
            2.02717201,
            2.02717201,
            2.02717201,
            2.77675054,
            2.77675054,
            2.77675054,
            2.77675054,
            2.77675054,
            0.83245259,
            0.83245259,
            0.83245259,
            0.83245259,
            0.83245259,
            0.83245259,
            4.95779263,
            4.95779263,
            4.95779263,
            4.95779263,
            4.95779263,
            4.95779263,
            4.95779263,
            2.52359739,
            2.52359739,
            2.52359739,
            2.52359739,
            2.52359739,
            2.52359739,
            2.52359739,
            2.52359739,
            2.69301628,
            2.69301628,
            2.69301628,
            2.69301628,
            2.69301628,
            2.69301628,
            2.69301628,
            2.69301628,
            2.69301628,
        ],
        [
            0.0,
            0.0,
            1.41518902,
            1.41518902,
            1.41518902,
            0.80580058,
            0.80580058,
            0.71830831,
            0.71830831,
            0.71830831,
            1.77536892,
            1.77536892,
            1.77536892,
            1.77536892,
            0.62434822,
            0.62434822,
            0.62434822,
            2.14076603,
            2.14076603,
            2.14076603,
            2.14076603,
            0.49840908,
            0.49840908,
            0.49840908,
            0.49840908,
            2.0136344,
            2.0136344,
            2.0136344,
            2.0136344,
            2.0136344,
            2.25356928,
            2.25356928,
            2.25356928,
            2.25356928,
            2.25356928,
            2.25356928,
            1.85187078,
            1.85187078,
            1.85187078,
            1.85187078,
            1.85187078,
            1.85187078,
            1.85187078,
            1.36014098,
            1.36014098,
            1.36014098,
            1.36014098,
            1.36014098,
            1.36014098,
            1.36014098,
            1.36014098,
            2.35895331,
            2.35895331,
            2.35895331,
            2.35895331,
            2.35895331,
            2.35895331,
            2.35895331,
            2.35895331,
            2.35895331,
        ],
    ]
)

from mpi4py import MPI

comm = MPI.COMM_WORLD
comm_rank = comm.Get_rank()
comm_size = comm.Get_size()

if __name__ == "__main__":
    if comm_rank == 0:
        argparser = argparse.ArgumentParser()

        argparser.add_argument("box_res", type=str, help="box size and resolution label, e.g. L1000N1800")
        argparser.add_argument("sim_name", type=str, help="name of the simulation, e.g. HYDRO_FIDUCIAL")

        argparser.add_argument("mask_filename", type=str, help="mask filename")
        argparser.add_argument("output_dir", type=str, help="base directory to write masks .hdf5 files too")

        argparser.add_argument("lightcone_nr", type=int, help="observer number of the lightcone")

        argparser.add_argument("--nside", type=int, default=2048, help="Healpix map Nside if the output binary mask")
        argparser.add_argument(
            "--nshell", type=int, default=59, help="number of lightcone shells to create a binary mask for"
        )
        argparser.add_argument(
            "--bin_method",
            type=str,
            default="both",
            choices=["discrete", "cumulative", "both"],
            help="which mass-bin definition(s) to build masks for",
        )
        argparser.add_argument(
            "--halo_lightcone_dir",
            type=str,
            default="sorted_hbt_lightcone_halos",
            help="directory of the halo lightcones, relative to the simulation's directory (or absolute)",
        )
        args = argparser.parse_args()

        args.lightcone_nr = np.asarray([args.lightcone_nr])

    else:
        args = None

    args = comm.bcast(args)

    # Define the Simulation: its SOAP catalogues and output list.
    # Its directory is found as for any FLAMINGO simulation (see docs/user_guide/new_simulations_and_suites)
    simulation = Simulation.from_label(args.box_res, args.sim_name)

    # formatted path to the halo lightcone files, in the simulation's directory
    halo_cat_format = args.halo_lightcone_dir + "/lightcone{lightcone_nr}/lightcone_halos_{snap_nr:04d}.hdf5"

    # get rotation angles in degree
    colatitiudes = ROTATIONS_L1[0, :] * 180 / np.pi
    longitudes = ROTATIONS_L1[1, :] * 180 / np.pi

    # mask M500c and use apatures of R500c
    mass_property = "SO/500_crit/TotalMass"
    radius_property = "SO/500_crit/SORadius"
    mass_units = "Msun"

    # create masks using the same methods as make smoothed maps
    write_binary_masks(
        simulation,
        halo_cat_format,
        mass_property,
        radius_property,
        nshell=args.nshell,
        nside=args.nside,
        latitudes=colatitiudes,
        longitudes=longitudes,
        lightcone_numbers=args.lightcone_nr,
        mask_filename=args.mask_filename,
        output_dir=args.output_dir,
        comm=comm,
        bin_method=args.bin_method,
        mass_units=mass_units,
        log_mass_bin_range=None,
        log_mass_bin_width=None,
        scale_radius=None,
        hdf5_dset_kwargs=None,
    )
