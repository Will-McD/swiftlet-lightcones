#!/bin/env python
"""
The square beam counterpart of ``snapshot_beam_zoom_on_halos``, zoom on haloes with SnapshotSquareBeam lightcones.
"""

import argparse
import os
import numpy as np
from pathlib import Path
from swiftlet.snapshot_cosmology import SnapshotCosmology
from swiftlet.snapshot_lightcone import SnapshotSquareBeam
from swiftlet.simulation_suites import Simulation
from plot_settings import plot_settings

# the halo search, the maps and the plot of the circular beam's example, in the same directory
from snapshot_beam_zoom_on_halos import (
    PROPERTIES,
    SMOOTHING_MARGIN,
    comoving_distance_to_redshift,
    find_candidate_halos,
    halo_maps,
    plot_halo_zooms,
    select_halos,
    snapshot_boxsize,
    zoom_axes,
    zoom_geometry,
    zoom_margin,
)



if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Zoom on haloes in SnapshotSquareBeam lightcones of a FLAMINGO or COLIBRE simulation"
    )
    parser.add_argument(
        "--box_res",
        default="L1000N1800",
        help="box size and resolution label, e.g. L1000N1800 (FLAMINGO L1_m9) or L0400N3008 (COLIBRE L400_m7)",
    )
    parser.add_argument(
        "--sim_name", default="HYDRO_FIDUCIAL", help="name of the simulation, e.g. HYDRO_FIDUCIAL or Thermal"
    )
    parser.add_argument(
        "--soap_dir", default=None, help="directory of the SOAP catalogues, by default <simulation>/SOAP-HBT"
    )
    parser.add_argument("--n_halos", type=int, default=3, help="number of haloes to zoom on")
    parser.add_argument("--log_mass", type=float, default=14.0, help="target log10(M200c / Msun) of the haloes")
    parser.add_argument("--log_mass_width", type=float, default=0.1, help="half width [dex] of the mass range")
    parser.add_argument("--z_max", type=float, default=0.2, help="largest redshift of the haloes")
    parser.add_argument(
        "--pixel_size",
        type=float,
        default=0.01,
        help="size [cMpc] of the pixels at the halo",
    )
    parser.add_argument("--kernel", default=None, help="SPH kernel, e.g. wendland_c2 (default: the simulation's)")
    parser.add_argument(
        "--output_dir", default="./example_outputs/snapshot_square_beam_zoom_on_halos", help="output directory"
    )
    args = parser.parse_args()
    plot_settings()

    # the simulation, its paths, output redshifts, cosmology and box, read locally on COSMA
    simulation = Simulation.from_label(args.box_res, args.sim_name)
    soap_format = simulation.soap_format
    if args.soap_dir is not None:
        soap_format = os.path.join(args.soap_dir, os.path.basename(soap_format))
    cosmo = SnapshotCosmology.from_simulation(simulation).COSMO
    boxsize = snapshot_boxsize(simulation)  # [Mpc]
    box_centre = np.full(3, 0.5 * boxsize)
    print(
        f"{simulation.box_res}/{simulation.name} ({simulation.suite.name}): box {boxsize:g} cMpc, "
        f"{len(simulation.output_redshifts)} snapshots, SOAP catalogues {soap_format}"
    )

    output_dir = args.output_dir
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    # haloes with M200c within log_mass_width dex of 10^log_mass Msun, out to z_max but inside the box
    z_box_corner = float(comoving_distance_to_redshift(cosmo, 0.5 * np.sqrt(3.0) * boxsize))
    z_max = min(args.z_max, z_box_corner)

    # half width of the zooms and half depth of the beam around each halo, in units of R200c
    zoom_r200c = 4.0
    depth_r200c = 4.0

    print(
        f"\nHaloes with M200c within {args.log_mass_width} dex of 10^{args.log_mass:g} Msun, snapshots at z < {z_max}:"
    )
    candidates = find_candidate_halos(
        soap_format, simulation, z_max, (args.log_mass - args.log_mass_width, args.log_mass + args.log_mass_width)
    )

    # the region the square beam reaches around each halo must stay in the box tile (0, 0, 0): out to its corners,
    # sqrt(2) times the half width of the square, and the depth of the slab
    zoom_radius = zoom_r200c * candidates["R200c"]
    margin = zoom_margin(candidates["R200c"], zoom_r200c, depth_r200c)
    chosen = select_halos(candidates, box_centre, cosmo, simulation, z_max, margin, args.n_halos, args.log_mass)

    # a square beam pointing at each halo, and its maps
    zooms, halos = [], []
    for idx in chosen:
        halo = {name: values[idx] for name, values in candidates.items()}
        snap_nr = int(halo["SnapshotNumber"])
        offset = halo["SOAPCentre"] - box_centre  # the halo relative to the observer, at the centre of the box
        distance = np.linalg.norm(offset)
        redshift = float(comoving_distance_to_redshift(cosmo, distance))
        beam_vector = offset / distance
        depth = depth_r200c * halo["R200c"]
        beam_redshift_range = tuple(
            comoving_distance_to_redshift(cosmo, np.array([distance - depth, distance + depth]))
        )

        # the square beam, its sides along the image (its first side axis to the right) and reaching the smoothing
        # margin beyond the zoom, zoom_r200c R200c from the halo to each side
        right, up = zoom_axes(beam_vector)
        zoom_angle = zoom_r200c * halo["R200c"] / distance
        ang_side_length_deg = float(2.0 * np.degrees(np.arctan(SMOOTHING_MARGIN * np.tan(zoom_angle))))
        square_beam = SnapshotSquareBeam(
            simulation=simulation,
            beam_vector=beam_vector,
            ang_side_length_deg=ang_side_length_deg,
            square_rotation_deg=SnapshotSquareBeam.rotation_to(beam_vector, right),
            orientation_seed=0,
            orientation_lock=None,
            verbose=1,
        )
        # the zoom's pixels along the beam's sides, its side axes are right-handed with its axis, so its second side
        # axis is down, and the image's y axis is up, -side_axes[1]
        u, v = square_beam.side_axes
        geometry = zoom_geometry(square_beam.beam_vec, zoom_angle, args.pixel_size / distance, side_axes=(u, -v))

        print(
            f"\nhalo {halo['HaloCatalogueIndex']} of snapshot {snap_nr}: "
            f"M200c {halo['M200c']:.4e} Msun, R200c {halo['R200c']:.3f} cMpc"
            f"\n\tSOAP centre ({', '.join(f'{x:.2f}' for x in halo['SOAPCentre'])}) cMpc, "
            f"relative to the box centre ({', '.join(f'{x:.2f}' for x in offset)}) cMpc"
            f"\n\tsquare beam along ({', '.join(f'{x:.4f}' for x in beam_vector)}), "
            f"{ang_side_length_deg:.3f} deg side, turned {square_beam.square_rotation_deg:.1f} deg, "
            f"{beam_redshift_range[0]:.4f} < z <= {beam_redshift_range[1]:.4f}, "
            f"maps of {geometry.shape[0]} x {geometry.shape[1]} pixels"
        )

        beam_particles = {}
        for ptype, property_names in PROPERTIES.items():
            beam_particles[ptype] = square_beam.place_snapshot_particles_in_shell(
                lightcone_redshift_range=beam_redshift_range,
                property_names=property_names,
                particle_types=[ptype],
            )[ptype]

        # check the halo is where it is expected in the beam, i.e. in tile (0, 0, 0), which is not re-oriented
        beam_centre = square_beam.snapshot_to_lightcone(snap_nr, halo["SOAPCentre"][None, :], tile=(0, 0, 0))[0]
        if not np.allclose(beam_centre, offset, atol=1e-4):
            raise RuntimeError(f"halo placed at {beam_centre} in the square beam, expected {offset}")

        zooms.append(halo_maps(beam_particles["PartType0"], geometry, distance, kernel=args.kernel))
        del beam_particles

        halos.append(
            {
                "R200c": halo["R200c"],
                "distance": distance,
                "label": rf"$M_{{200c}}$ = {halo['M200c'] / 1e14:.2f}$\times 10^{{14}}$ M$_\odot$"
                + "\n"
                + rf"$z$ = {redshift:.3f}",
            }
        )

    # a row of zooms for each halo
    output_filename = (
        f"{output_dir}/snapshot_square_beam_zoom_on_{len(chosen)}_halos.{simulation.box_res}.{simulation.name}.png"
    )
    plot_halo_zooms(zooms, halos, output_filename)
    print(f"\nSaved as: {output_filename}")
