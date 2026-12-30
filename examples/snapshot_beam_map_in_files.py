#!/bin/env_python
"""
Make high resolution maps of a square beam in discrete redshift shells and write them to files.

For each shell of a SnapshotSquareBeam from the FLAMINGO L1_m9 fiducial simulation:

1.  The particles of the ligtcones redshift shell are read in batches.
2.  The maps are a gnomonic grid split into nr_files regions (2 x 2 by default) and each region is written to its own 
    file. 
3.  A virtual file links each of the files made for a given shell.

The maps of each redshift shell are:
    - GasMass:              gas mass (smoothed)
    - GasMassTemperature:   gas mass times temperature divided by GasMass, i.e. the mass weighted temperature (smoothed)
    - DarkMatterMass:       dark matter mass (not smoothed)

The virtual file for each shell is read, the maps are downsampled and then plotted. A small window of the full 
resolution plot is shown besides them. 

The output files are structured as:  
    - ``<output_dir>/<basename>_shells/shell_<n>/<basename>.shell_<n>.<i>.hdf5``
    - ``<basename>.shell_<n>.virtual.hdf5``.
"""

import argparse
from functools import partial
from itertools import pairwise
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from swiftlet.lightcone_map_files import read_shell_map, write_shell_from_pieces, write_virtual_shell_file
from swiftlet.lightcone_maps import SnapshotLightconeMap, shell_pieces
from swiftlet.map_geometry import GnomonicGeometry
from swiftlet.simulation_suites import Simulation
from swiftlet.snapshot_lightcone import SnapshotSquareBeam

# functions for particle values to add to the maps

def mass(particle_data, ptype):
    """
    Returns the value each particle adds to the map: its mass.

    :param  particle_data:  the particles' properties
    :type   particle_data:  dict
    :param  ptype:          the particle type
    :type   ptype:          str
    """
    return particle_data["Masses"]


def mass_temperature(particle_data, ptype):
    """
    Returns the mass times the temperature of each gas particle.

    :param  particle_data:  the particles' properties
    :type   particle_data:  dict
    :param  ptype:          the particle type
    :type   ptype:          str
    """
    return particle_data["Masses"] * particle_data["Temperatures"]


# the maps of each particle type: 
MAPS = {
    "PartType0": (
        ["Masses", "Temperatures", "SmoothingLengths"],
        True,
        {"GasMass": mass, "GasMassTemperature": mass_temperature},
    ),
    "PartType1": (["Masses"], False, {"DarkMatterMass": mass}),
}


def write_shell_maps(beam, geometry, z_range, shell_nr, output_dir, basename, args):
    """
    Fill and write the maps of one redshift shell.

    :param  beam:       the beam lightcone
    :type   beam:       SnapshotSquareBeam
    :param  geometry:   the whole maps' pixels
    :type   geometry:   GnomonicGeometry
    :param  z_range:    minimum and maximum redshift of the shell
    :type   z_range:    tuple
    :param  shell_nr:   number of the shell
    :type   shell_nr:   int
    :param  output_dir: directory of the map files
    :type   output_dir: str
    :param  basename:   name of the lightcone in the file names
    :type   basename:   str
    :param  args:       the command line arguments
    :type   args:       argparse.Namespace
    """
    for ptype, (properties, smooth, value_functions) in MAPS.items():
        # get pieces of the lightcone 
        pieces = partial(
            shell_pieces, beam, z_range, ptype, properties, max_particles_per_read=args.max_particles_per_read
        )
        nr = write_shell_from_pieces(
            pieces,
            geometry,
            ptype,
            value_functions,
            output_dir,
            basename,
            shell_nr,
            nr_files=tuple(args.nr_files),
            files_per_pass=args.files_per_pass,
            kernel=args.kernel,  # None: the simulation's, read from its snapshots
            simulation=beam.simulation,  # its kernel, and its cosmology for the shell's comoving radii
            smooth=smooth,
            overwrite=True,  # replace the maps if the example is run again
        )
        names = ", ".join(value_functions)
        print(f"shell {shell_nr} ({z_range[0]} < z < {z_range[1]}): {names} of {nr} {ptype} particles")
    return write_virtual_shell_file(output_dir, basename, shell_nr)


def plot_shell(virtual_file, output_dir, basename, shell_nr, zoom_deg, plot_filename):
    """
    Plot a shell's gas surface density and mass weighted temperature. 
    
    Downsample the whole map before plotting and show a small window at full resoluiton.


    :param  virtual_file:   the shell's virtual file
    :type   virtual_file:   str
    :param  output_dir:     directory of the map files
    :type   output_dir:     str
    :param  basename:       name of the lightcone in the file names
    :type   basename:       str
    :param  shell_nr:       number of the shell
    :type   shell_nr:       int
    :param  zoom_deg:       width [deg] of the window read at full resolution, about the beam's axis
    :type   zoom_deg:       float
    :param  plot_filename:  path of the image to write
    :type   plot_filename:  str
    """
    gas = SnapshotLightconeMap.read(virtual_file, "GasMass")
    geometry = gas.geometry
    
    # downsampled to at most about 1000 pixels a side and preserve the sum of the map (power=-2)
    factor = max(1, max(geometry.shape) // 1000)
    while any(n % factor for n in geometry.shape):  # a factor the map divides into whole new pixels
        factor -= 1

    whole = {
        name: SnapshotLightconeMap.read(virtual_file, name).downsample(factor)
        for name in ("GasMass", "GasMassTemperature")
    }

    # a zoom window of the full resolution map
    half_npix = int(0.5 * zoom_deg / geometry.pixel_size_deg)
    centre = [int(-f) for f in geometry.first_pixel]  # the pixel at the axis, from the first pixel
    first = tuple(geometry.first_pixel[k] + centre[k] - half_npix for k in (0, 1))
    window = geometry.window(first, (2 * half_npix, 2 * half_npix))
    zoom = {name: read_shell_map(output_dir, basename, shell_nr, name, window=window) for name in whole}

    fig, axes = plt.subplots(2, 2, figsize=(9, 8), constrained_layout=True)
    for column, maps in enumerate((whole, zoom)):
        sigma = maps["GasMass"].per_steradian.to("Msun/deg**2")
        gas_mass = maps["GasMass"].map
        temperature = maps["GasMassTemperature"].map / np.where(gas_mass > 0, gas_mass, np.nan * gas_mass.units)
        g = maps["GasMass"].geometry
        inside = g.in_beam  # pixels outside the beam get only the edges of kernels of particles inside: blank them
        extent = np.rad2deg([g.x_edges[0], g.x_edges[-1], g.y_edges[0], g.y_edges[-1]])
        for row, (values, label, cmap) in enumerate(
            (
                (sigma.value, r"$\Sigma_{\rm gas}$ [M$_\odot$ deg$^{-2}$]", "viridis"),
                (temperature.to_value("K"), r"$T_{\rm gas}$ (mass weighted) [K]", "inferno"),
            )
        ):
            shown = np.where(inside & (values > 0), values, np.nan)
            # values are indexed (x, y): transposed for imshow
            image = axes[row, column].imshow(shown.T, origin="lower", extent=extent, norm=LogNorm(), cmap=cmap)
            fig.colorbar(image, ax=axes[row, column], label=label)
            axes[row, column].set_xlabel("x [deg]")
            axes[row, column].set_ylabel("y [deg]")
        title = f"downsampled {factor}x" if column == 0 else f"window at {geometry.pixel_size_deg:g} deg pixels"
        axes[0, column].set_title(title)
    
    z_range = gas.redshift_range
    
    fig.suptitle(
        f"shell {shell_nr}: ${z_range[0]:g} < z < {z_range[1]:g}$, {geometry.shape[0]} x {geometry.shape[1]} pixels"
    )
    fig.savefig(plot_filename, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="High resolution maps of a square beam, written to shell files.")
    parser.add_argument("--box_res", default="L1000N1800", help="box size and resolution label (L1_m9)")
    parser.add_argument("--sim_name", default="HYDRO_FIDUCIAL", help="name of the simulation")
    parser.add_argument(
        "--z_edges", type=float, nargs="+", default=[0.0, 0.05, 0.1], help="redshifts of the shells' edges"
    )
    parser.add_argument("--beam_vector", type=float, nargs=3, default=[1.0, 2.0, 3.0], help="direction of the beam")
    parser.add_argument("--side_deg", type=float, default=5.0, help="side [deg] of the square beam")
    parser.add_argument("--pixel_size_deg", type=float, default=0.001, help="width [deg] of the pixels")
    parser.add_argument("--nr_files", type=int, nargs=2, default=[2, 2], help="files of each shell along x and y")
    parser.add_argument("--files_per_pass", type=int, default=1, help="files' regions filled in each pass")
    parser.add_argument(
        "--max_particles_per_read", type=int, default=10_000_000, help="the most particles held at once"
    )
    parser.add_argument("--zoom_deg", type=float, default=0.5, help="width [deg] of the full resolution window plotted")
    parser.add_argument("--kernel", default=None, help="SPH kernel, e.g. wendland_c2 (default: the simulation's)")
    parser.add_argument("--output_dir", default="./example_outputs/beam_map_in_files", help="output directory")
    args = parser.parse_args()


    simulation = Simulation.from_label(args.box_res, args.sim_name)
    beam = SnapshotSquareBeam(
        simulation, beam_vector=args.beam_vector, ang_side_length_deg=args.side_deg, orientation_lock="cube", verbose=0
    )

    # get geometry of the gnomonic map that covers the beams cross-section in each redshift shell. 
    geometry = GnomonicGeometry.from_metadata(beam.lightcone_metadata(), pixel_size_deg=args.pixel_size_deg)
    print(f"{simulation.box_res}/{simulation.name}: {beam}, maps on a {geometry!r}")

    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    basename = "lightcone_beam"
    
    for shell_nr, z_range in enumerate(pairwise(args.z_edges)):
        virtual_file = write_shell_maps(beam, geometry, z_range, shell_nr, args.output_dir, basename, args)
        plot_filename = f"{args.output_dir}/{basename}.shell_{shell_nr}.png"
        plot_shell(virtual_file, args.output_dir, basename, shell_nr, args.zoom_deg, plot_filename)
        print(f"shell {shell_nr}: maps linked in {virtual_file}, plotted in {plot_filename}")