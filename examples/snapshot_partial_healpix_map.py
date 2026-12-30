#!/bin/env python
"""
Make partial HEALPix maps of beams at a high nside (8192 by default) and then plot them next to a lower nside all-sky 
version. 

For two circular beams of the FLAMINGO L1_m9 fiducial simulation, side by side on the sky:

1.  Each beam's gas mass is mapped on a partial HEALPix map, with smoothing.
2.  Make a map containg both beams by joining the two maps together by their pixels (HEALPix pixel indices tell where each partial maps pixels belong 
    in an all-sky map). This works as the beams don't overlap, are filled with the same particle types and the beam 
    lightcones only differ in their beam_vectors.
3.  Write both partial maps to a .hdf5 file and then read it back in. In the file the group GasMass has the datasets 
    ipix and values, which are the HEALPix pixel indices and pixel values of the pixels in 
    the partial HEALPix maps. 
4.  The read in map is plotted twice. First, as a partial map shown at full resolution (from its pixels' centres) and 
    secondly as a downsampled all-sky map.
"""

import argparse
from pathlib import Path

import healpy as hp
import matplotlib.pyplot as plt
import numpy as np
import unyt
from matplotlib.colors import LogNorm
from swiftlet.lightcone_maps import SnapshotLightconeMap, make_healpix_map
from swiftlet.simulation_suites import Simulation
from swiftlet.snapshot_lightcone import SnapshotBeam

# functions for particle values added to maps:
def gas_mass(particle_data, ptype):
    """
    Returns the value each gas particle adds to the map: its mass.

    :param  particle_data:  the particles' properties
    :type   particle_data:  dict
    :param  ptype:          the particle type
    :type   ptype:          str
    """
    return particle_data["Masses"]


def beam_vectors(main_axis, separation_deg):
    """
    Returns the axes of two beams either side of the main axis, separation_deg apart.

    :param  main_axis:           the direction between the beams
    :type   main_axis:           numpy.ndarray
    :param  separation_deg: angle [deg] between the beams' axes
    :type   separation_deg: float
    """
    axis = np.asarray(main_axis, dtype=float) / np.linalg.norm(main_axis)
    across = np.cross(axis, [0.0, 0.0, 1.0])
    across /= np.linalg.norm(across)
    return [axis + np.tan(np.deg2rad(sign * 0.5 * separation_deg)) * across for sign in (-1, 1)]


def make_maps(simulation, axis, args):
    """
    Returns the partial HEALix map of the two beams' gas mass, put together from each beam's map.

    :param  simulation: the simulation
    :type   simulation: swiftlet.simulation_suites.Simulation
    :param  axis:       the direction between the beams
    :type   axis:       numpy.ndarray
    :param  args:       the command line arguments
    :type   args:       argparse.Namespace
    """
    z_range = (args.zmin, args.zmax)
    maps = []
    for beam_vector in beam_vectors(axis, args.separation_deg):
        beam = SnapshotBeam(
            simulation, beam_vector=beam_vector, ang_radius_deg=args.radius_deg, orientation_lock="cube"
        )
        gas = beam.place_snapshot_particles_in_shell(z_range, ["Masses", "SmoothingLengths"], "PartType0")
        gas_map = make_healpix_map(gas, "PartType0", gas_mass, args.nside, kernel=args.kernel, make_all_sky=False)
        print(f"beam along {np.round(beam.beam_vec, 4)}: {len(gas_map.ipix)} of {hp.nside2npix(args.nside)} pixels")
        maps.append(gas_map)

    # put together by their pixels (the beams are checked not to overlap): the pixels both reach add up
    both = maps[0].add_map(maps[1])
    print(f"both beams: {len(both.ipix)} pixels")
    return both


def plot_gas_mass_map(
        gas_map, 
        axis, 
        width_deg, 
        downsample_factor, 
        plot_filename, 
        map_units=unyt.solMass * unyt.degree**-2
    ):
    """
    Plot the partial HEALPix maps (at full resolutoin) and a down sampled all-sky HEALPix map from combining the 
    partial HEALPix maps. 

    The maps are assumed to show the smoothed gas mass [Msun/deg^2]

    :param  gas_map:            the partial map
    :type   gas_map:            SnapshotLightconeMap
    :param  axis:               the direction to centre the plots on
    :type   axis:               numpy.ndarray
    :param  width_deg:          width [deg] of the downsampled map's plot
    :type   width_deg:          float
    :param  downsample_factor:  pixels along each side of the downsampled map's pixels (a power of two)
    :type   downsample_factor:  int
    :param  plot_filename:      path of the image to write
    :type   plot_filename:      str
    :param  map_units:          units the map is plotted with, must be per steradian, degree^2 or some equivalent
    :type   map_units:          str or unyt.unit_object.Unit
    """
    nside = gas_map.nside
    lon, lat = hp.pix2ang(nside, gas_map.ipix, lonlat=True)
    sigma = gas_map.per_steradian.to(map_units).value
    z_range = gas_map.redshift_range

    # set up the figure to show the plots. 

    fig = plt.figure(figsize=(12, 5))
    ax = fig.add_subplot(1, 2, 1)
    filled = sigma > 0
    points = ax.scatter(lon[filled], lat[filled], c=sigma[filled], s=0.5, norm=LogNorm(), marker="s", linewidths=0)
    fig.colorbar(points, ax=ax, label=r"$\Sigma_{\rm gas}$ [M$_\odot$ deg$^{-2}$]")
    ax.set_xlabel("longitude [deg]")
    ax.set_ylabel("latitude [deg]")
    ax.set_title(f"nside {nside}: the values at ipix, ${z_range[0]:g} < z < {z_range[1]:g}$")

    # downsampled first (the sums of blocks of pixels), then placed in an all-sky map by its ipix
    low = gas_map.downsample(downsample_factor)
    all_sky = low.to_all_sky().per_steradian.to(map_units).value
    all_sky[all_sky <= 0] = hp.UNSEEN
    centre_lon, centre_lat = hp.vec2ang(np.asarray(axis, dtype=float), lonlat=True)

    # put units into latex form for plot colour bar
    if isinstance(map_units, str):
        unit_str = "\\Sigma_{\\rm gas}" + f" [{map_units.units.latex_repr}]"
    elif isinstance:
        unit_str = "\\Sigma_{\\rm gas}" + f" [{map_units.units.latex_repr}]"
    else:
        raise ValueError(
            "map units not recognised, must be a string or unyt.unit_object.Unit object, "
            "i.e. Msun*degree**-2 or unyt.solMass * unyt.degree**-2 "
            )
    hp.gnomview(
        all_sky,
        rot=(centre_lon[0], centre_lat[0]),
        xsize=int(np.ceil(60.0 * width_deg / hp.nside2resol(low.nside, arcmin=True))),
        reso=hp.nside2resol(low.nside, arcmin=True),
        norm="log",
        fig=fig.number,
        sub=(1, 2, 2),
        title=f"nside {low.nside}, placed in an all-sky map",
        unit=rf"{unit_str}",
    )
    
    fig.savefig(plot_filename, dpi=200, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Partial HEALPix maps of two beams side by side at a high nside.")
    parser.add_argument("--box_res", default="L1000N1800", help="box size and resolution label (L1_m9)")
    parser.add_argument("--sim_name", default="HYDRO_FIDUCIAL", help="name of the simulation")
    parser.add_argument("--zmin", type=float, default=0.0, help="minimum redshift of the shell")
    parser.add_argument("--zmax", type=float, default=0.1, help="maximum redshift of the shell")
    parser.add_argument("--nside", type=int, default=8192, help="HEALPix resolution of the maps")
    parser.add_argument("--axis", type=float, nargs=3, default=[1.0, 2.0, 3.0], help="direction between the beams")
    parser.add_argument("--radius_deg", type=float, default=1.0, help="radius [deg] of each beam")
    parser.add_argument("--separation_deg", type=float, default=2.1, help="angle [deg] between the beams' axes")
    parser.add_argument("--downsample", type=int, default=8, help="factor (a power of two) of the all-sky plot")
    parser.add_argument("--kernel", default=None, help="SPH kernel, e.g. wendland_c2 (default: the simulation's)")
    parser.add_argument("--output_dir", default="./example_outputs/partial_healpix_map", help="output directory")
    args = parser.parse_args()

    simulation = Simulation.from_label(args.box_res, args.sim_name)
    both = make_maps(simulation, args.axis, args)

    # written as the group GasMass: GasMass/ipix (has attributes nside and order) and GasMass/values
    Path(args.output_dir).mkdir(parents=True, exist_ok=True)
    filename = f"{args.output_dir}/partial_gas_mass.nside_{args.nside}.hdf5"
    both.write(filename, "GasMass", overwrite=True)
    read = SnapshotLightconeMap.read(filename, "GasMass")
    print(f"written to and read from {filename}: {read.geometry!r}")

    plot_filename = filename.replace(".hdf5", ".png")
    width_deg = 1.5 * (args.separation_deg + 2.0 * args.radius_deg)  # both beams, with a margin
    plot_gas_mass_map(read, args.axis, width_deg, args.downsample, plot_filename)
    print(f"saved {plot_filename}")
