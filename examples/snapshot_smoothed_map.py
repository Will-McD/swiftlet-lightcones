#!/bin/env python
"""
This example script shows the construction of an all-sky HEALPix map of the smoothed gas mass (SmoothedGasMass) for
redshifts  0.05 - 0.075 using a Snapshot Lightcone for the COLIBRE L400_m7 Thermal and FLAMINGO L1_m9 fiducial
simulations.
"""

import argparse
from pathlib import Path
import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
from mpi4py import MPI
from swiftlet.lightcone_maps import SnapshotLightconeMap, add_pieces, make_empty_maps, shell_pieces
from swiftlet.map_geometry import HealpixGeometry
from swiftlet.simulation_suites import Simulation
from swiftlet.snapshot_lightcone import SnapshotAllSky


comm = MPI.COMM_WORLD
comm_rank = comm.Get_rank()


def message(m):
    """
    Print a message on rank 0 only.

    :param  m:  message to print
    :type   m:  str
    """
    if comm_rank == 0:
        print(m, flush=True)

def gas_mass(particle_data, ptype):
    """
    Returns the value each gas particle adds to the map: its mass.
    :param  particle_data:  the particles' properties
    :type   particle_data:  dict
    :param  ptype:          the particle type
    :type   ptype:          str
    """
    return particle_data["Masses"]


def plot_map(map_filename, dataset_name, plot_filename):
    """
    Plot a map written by make_map as an all-sky Mollweide projection of log10 of the pixel values.

    :param  map_filename:   path of the HDF5 file with the map
    :type   map_filename:   str
    :param  dataset_name:   name of the map dataset, e.g. "SmoothedGasMass"
    :type   dataset_name:   str
    :param  plot_filename:  path of the image to write
    :type   plot_filename:  str
    """
    sky_map = SnapshotLightconeMap.read(map_filename, dataset_name)
    map_values = sky_map.values
    zmin, zmax = sky_map.redshift_range

    # log10 of the pixel values, empty pixels are not shown
    log_map = np.full(map_values.shape, hp.UNSEEN)
    filled = map_values > 0
    log_map[filled] = np.log10(map_values[filled])
    vmin, vmax = np.percentile(log_map[filled], [1, 99.9]) if np.any(filled) else (None, None)

    hp.mollview(
        log_map,
        title=rf"{dataset_name}, ${zmin:.3f} < z < {zmax:.3f}$, nside={sky_map.nside}",
        unit=rf"$\log_{{10}}$ ({sky_map.units} per pixel)",
        cmap="magma",
        badcolor="grey",
        min=vmin,
        max=vmax,
    )
    plt.savefig(plot_filename, dpi=300, bbox_inches="tight")
    plt.close()


def make_map(
    snap_all_sky, redshift_range, nside, output_filename, args, ptype="PartType0", dataset_name="SmoothedGasMass"
):
    """
    Make, write and plot the smoothed gas mass map of the lightcones redshift shell, each rank filling its own range of 
    pixels.

    :param  snap_all_sky:       SnapshotAllSky, one on each rank, with the same orientation on every rank
    :type   snap_all_sky:       SnapshotAllSky
    :param  redshift_range:     minimum and maximum redshift of the shell [z_min, z_max]
    :type   redshift_range:     tuple
    :param  nside:              HEALPix resolution of the map
    :type   nside:              int
    :param  output_filename:    path of the HDF5 file to write the map to
    :type   output_filename:    str
    :param  args:               the command line arguments
    :type   args:               argparse.Namespace
    :param  ptype:              particle type
    :type   ptype:              str
    :param  dataset_name:       name of the map dataset
    :type   dataset_name:       str
    """
    # this rank's range of the map's pixels, and its share of the shell's files read a batch at a time
    maps = make_empty_maps(
        HealpixGeometry(nside), [dataset_name], kernel=args.kernel, simulation=snap_all_sky.simulation, comm=comm
    )

    pieces = shell_pieces(
        snap_all_sky,
        redshift_range,
        ptype,
        ["Masses", "SmoothingLengths"],
        max_particles_per_read=args.max_particles_per_read,
        comm=comm,
    )
    nr = add_pieces(maps, pieces, ptype, {dataset_name: gas_mass}, comm=comm)
    message(f"{nr:.4e} gas particles in the lightcone shell smoothed onto the map")

    # the parts put together on rank 0, which writes and plots the map
    sky_map = maps[dataset_name].gather(comm)
    if comm_rank == 0:
        # the sum over the map is the sum of the values added: every particle's weights sum to one
        added = sky_map.added[0]["sum_of_values"]
        message(f"Ratio (map sum / total values added to the map) = {np.sum(sky_map.values) / added} (should be 1.0)")
        sky_map.write(output_filename, dataset_name, overwrite=True)
        message(f"Map written to: {output_filename}")

        plot_filename = output_filename.replace(".hdf5", ".png")
        plot_map(output_filename, dataset_name, plot_filename)
        message(f"Map plot saved as: {plot_filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="All-sky smoothed gas mass map of a COLIBRE lightcone shell.")
    parser.add_argument("--box_res", default="L0400N3008", help="box size and resolution label (L400_m7)")
    parser.add_argument("--sim_name", default="Thermal", help="name of the simulation")
    parser.add_argument("--zmin", type=float, default=0.05, help="minimum redshift of the shell")
    parser.add_argument("--zmax", type=float, default=0.1, help="maximum redshift of the shell")
    parser.add_argument("--nside", type=int, default=2048, help="HEALPix resolution of the map")
    parser.add_argument("--orientation_seed", type=int, default=0, help="seed of the box tile orientations")
    parser.add_argument(
        "--orientation_lock",
        default="cube",
        choices=["none", "cube", "sphere"],
        help="orientation lock of the box tiles",
    )
    parser.add_argument(
        "--max_particles_per_read", type=int, default=10_000_000, help="the most particles read at once"
    )
    parser.add_argument("--kernel", default=None, help="SPH kernel, e.g. wendland_c2 (default: the simulation's)")
    parser.add_argument("--output_dir", default="./example_outputs/colibre_smoothed_maps", help="output directory")
    args = parser.parse_args()

    # simulation to use, lightcone shell and map resolution
    simulation = Simulation.from_label(args.box_res, args.sim_name)
    redshift_range = (args.zmin, args.zmax)
    nside = args.nside

    # define output directory and file
    if comm_rank == 0:
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    comm.barrier()
    output_filename = f"{args.output_dir}/smoothed_gas_mass.z_{args.zmin:.3f}_{args.zmax:.3f}.nside_{nside}.hdf5"

    # the same lightcone on every rank, then each rank reads its own share of the files
    snap_all_sky = SnapshotAllSky(
        simulation=simulation,
        orientation_seed=args.orientation_seed,
        orientation_lock=args.orientation_lock,
        verbose=0,
    )
    message(
        (
            f"{simulation.box_res}/{simulation.name} ({simulation.suite.name}): "
            f"smoothed gas mass map of {args.zmin} < z < {args.zmax}, nside {nside}, on {comm.Get_size()} MPI ranks"
        )
    )
    make_map(snap_all_sky, redshift_range, nside, output_filename, args)
