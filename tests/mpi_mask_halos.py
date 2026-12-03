#!/bin/env python
"""Write halo masks with write_binary_masks on every MPI rank, for test_mask_halos.test_masks_on_several_ranks."""

import json
import sys
import numpy as np
from mpi4py import MPI
from swiftlet.mask_halos import write_binary_masks
from swiftlet.simulation_suites import Simulation

if __name__ == "__main__":
    args = json.loads(sys.argv[1])
    write_binary_masks(
        Simulation.from_path(args["simulation_dir"]),
        args["halo_format"],
        "SO/500_crit/TotalMass",
        "SO/500_crit/SORadius",
        nshell=args["nshell"],
        nside=args["nside"],
        latitudes=np.asarray(args["latitudes"]),
        longitudes=np.asarray(args["longitudes"]),
        lightcone_numbers=[0],
        mask_filename="masks.hdf5",
        output_dir=args["output_dir"],
        comm=MPI.COMM_WORLD,
        bin_method="both",
        log_mass_bin_range=args["log_mass_bin_range"],
        log_mass_bin_width=args["log_mass_bin_width"],
        scale_radius=args["scale_radius"],
        shell_redshift_file=args["shell_redshift_file"],
    )
