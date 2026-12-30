#!/bin/env python
"""
Make the figure of the quick start's "Mapping the beam" section from FLAMINGO L1_m10, read from the hdfstream server, 
with the code of the quick start.

Run from the top directory of the repository, on a machine that can reach dataweb.cosma.dur.ac.uk:

    python quickstart_beam_map_figure.py
"""

import hdfstream
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from swiftlet import Simulation, SnapshotBeam
from swiftlet.lightcone_maps import make_gnomonic_map

# the quick start's beam and gas particles
remote_dir = hdfstream.open("cosma", "/FLAMINGO")
sim = Simulation.from_label("L1000N0900", "L1_m10", remote=remote_dir)
snap_beam = SnapshotBeam(simulation=sim, beam_vector=(0, 0, 1), ang_radius_deg=2.5)

beam_particles = snap_beam.place_snapshot_particles_in_shell(
    lightcone_redshift_range=(0.01, 0.1),
    property_names=["Masses", "Temperatures"],
    particle_types=["PartType0"],
)


def gas_mass(particle_data, ptype):
    return particle_data["Masses"]


def gas_mass_temperature(particle_data, ptype):
    return particle_data["Masses"] * particle_data["Temperatures"]


# the quick start's maps and plot, with titles and saved for the docs
mass_map = make_gnomonic_map(beam_particles, "PartType0", gas_mass, pixel_size_deg=0.01)
grid = mass_map.geometry
mass_temperature_map = make_gnomonic_map(beam_particles, "PartType0", gas_mass_temperature, geometry=grid)

filled = grid.in_beam & (mass_map.values > 0)
sigma = mass_map.per_steradian.to("Msun/deg**2").value
with np.errstate(invalid="ignore", divide="ignore"):
    temperature = (mass_temperature_map.map / mass_map.map).to_value("K")
temperature[~filled] = np.nan

extent = np.rad2deg([grid.x_edges[0], grid.x_edges[-1], grid.y_edges[0], grid.y_edges[-1]])
fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
for ax, values, label, cmap in (
    (axes[0], np.where(filled, sigma, np.nan), r"$\Sigma_{\rm gas}$ [M$_\odot$ deg$^{-2}$]", "viridis"),
    (axes[1], temperature, r"$T_{\rm gas}$ (mass weighted) [K]", "inferno"),
):
    image = ax.imshow(values.T, origin="lower", extent=extent, norm=LogNorm(), cmap=cmap)
    fig.colorbar(image, ax=ax, label=label)
    ax.set_xlabel("x [deg]")
    ax.set_ylabel("y [deg]")
fig.suptitle(r"FLAMINGO L1_m10: gas of the beam along (0, 0, 1), 2.5 deg radius, $0.01 < z < 0.1$")

outfile_name = "docs/user_guide/images/quickstart_beam_map.png"
fig.savefig(outfile_name, dpi=150)
print("saved:\t"+outfile_name)

