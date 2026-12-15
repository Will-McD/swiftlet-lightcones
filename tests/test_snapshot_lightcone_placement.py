#!/bin/env python
"""
Tests of where SnapshotLightcone places objects, using small fake snapshots and SOAP catalogues
written to a temporary directory.

No simulation data is required.

- Haloes placed from a SOAP catalogue (place_halos_in_shell) end up exactly where a particle at the
  same position in the snapshot is placed (place_snapshot_particles_in_shell).
- Particles on a uniform lattice across the whole snapshot, placed in a shell reaching just under
  half a box length from the observer, end up on the same lattice centred on the observer, each once.
"""

import inspect
import json
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path
import numpy as np
import pytest
import unyt

h5py = pytest.importorskip("h5py")
astropy_cosmology = pytest.importorskip("astropy.cosmology")
snapshot_lightcone = pytest.importorskip("swiftlet.snapshot_lightcone")
from swiftlet import snapshot_redshifts
from swiftlet.simulation_suites import OUTPUT_LIST_NAME, Simulation, read_output_list, write_output_list

# make fake FLAMINGO snapshot data, with the output redshifts of FLAMINGO's 1 Gpc boxes
BOX_RES = "L1000N0900"
OUTPUT_REDSHIFTS = read_output_list(Path(__file__).resolve().parent / "data" / "output_lists" / "flamingo_L1.txt")
SNAPSHOTS = range(69, 78)  # z = 0 to 0.425, out to about 1.65 box lengths from the observer
BOXSIZE = 1000.0
NCELLS_AXIS = 8  # ensure multiple of 8
CELL_SIZE = BOXSIZE / NCELLS_AXIS
NFILES = 2
PTYPE = "PartType1"
MPC_CM = 3.08567758e24
UNITS_CGS = {
    "Unit length in cgs (U_L)": MPC_CM,
    "Unit mass in cgs (U_M)": 1.98841e43,
    "Unit time in cgs (U_t)": 3.08567758e19,
    "Unit temperature in cgs (U_T)": 1.0,
    "Unit current in cgs (U_I)": 1.0,
}

# haloes, with a particle at the centre of each
HALO_SIM = "HALO_TEST"
NHALOS = 4000
NEDGE = 400  # the first haloes of each snapshot sit exactly on cell faces or at the box origin

# uniform lattice of particles, offset by half a spacing from the box faces
LATTICE_SIM = "LATTICE_TEST"
LATTICE_SPACING = 25.0
R_MIN, R_MAX = 20.0, 0.5 * BOXSIZE - 1.0  # shell just inside half a box length from the observer


# tools for building fake SWIFT datasets:


def set_unit_attrs(dset, length_exponent, a_exponent, conversion=None):
    """
    Add SWIFT unit attributes to a dataset, and the CGS conversion factor SOAP adds.
    """
    for symbol in "ILMTt":
        dset.attrs[f"U_{symbol} exponent"] = [float(length_exponent if symbol == "L" else 0)]
    dset.attrs["a-scale exponent"] = [float(a_exponent)]
    dset.attrs["h-scale exponent"] = [0.0]
    if conversion is not None:
        dset.attrs["Conversion factor to physical CGS (including cosmological corrections)"] = [conversion]


def write_metadata(f, redshift):
    """
    Physical constants, cosmology and units, as written to SWIFT snapshots and SOAP catalogues.
    """
    constants = f.create_group("PhysicalConstants/CGS")
    constants.attrs["parsec"] = [3.08567758e18]
    constants.attrs["solar_mass"] = [1.98841e33]
    constants.attrs["newton_G"] = [6.674e-8]
    cosmology = f.create_group("Cosmology")
    cosmology.attrs["Redshift"] = [redshift]
    cosmology.attrs["Scale-factor"] = [1.0 / (1.0 + redshift)]
    cosmology.attrs["h"] = [0.68]
    for group_name in ("Units", "InternalCodeUnits"):
        group = f.create_group(group_name)
        for name, value in UNITS_CGS.items():
            group.attrs[name] = [value]


def write_snapshot(snap_dir, snap_nr, ids, pos):
    """
    Write one fake snapshot of dark matter particles, split over files by cell.
    """
    redshift = OUTPUT_REDSHIFTS[snap_nr]
    centres = (np.indices((NCELLS_AXIS,) * 3).reshape(3, -1).T + 0.5) * CELL_SIZE
    ncells = len(centres)
    cell_file = np.arange(ncells) % NFILES

    cell_idx = np.floor(pos / CELL_SIZE).astype(int)
    cell = (cell_idx[:, 0] * NCELLS_AXIS + cell_idx[:, 1]) * NCELLS_AXIS + cell_idx[:, 2]
    counts = np.bincount(cell, minlength=ncells)

    # offset of each cell within its file, every file holds the offsets of all cells
    offsets = np.zeros(ncells, dtype=int)
    for file_nr in range(NFILES):
        file_cells = np.flatnonzero(cell_file == file_nr)
        offsets[file_cells] = np.cumsum(counts[file_cells]) - counts[file_cells]

    snap_dir.mkdir(parents=True)
    for file_nr in range(NFILES):
        file_cells = np.flatnonzero(cell_file == file_nr)
        in_file = np.concatenate([np.flatnonzero(cell == c) for c in file_cells])

        with h5py.File(snap_dir / f"flamingo_{snap_nr:04d}.{file_nr}.hdf5", "w") as f:
            npart_file = np.zeros(7, dtype=int)
            npart_file[1] = len(in_file)
            npart_total = np.zeros(7, dtype=int)
            npart_total[1] = len(pos)
            header = f.create_group("Header")
            header.attrs["BoxSize"] = [BOXSIZE] * 3
            header.attrs["NumFilesPerSnapshot"] = [NFILES]
            header.attrs["NumPart_ThisFile"] = npart_file
            header.attrs["NumPart_Total"] = npart_total

            cells = f.create_group("Cells/Meta-data")
            cells.attrs["nr_cells"] = [ncells]
            cells.attrs["dimension"] = [NCELLS_AXIS] * 3
            cells.attrs["size"] = [CELL_SIZE] * 3
            f["Cells/Centres"] = centres
            f[f"Cells/Files/{PTYPE}"] = cell_file
            f[f"Cells/OffsetsInFile/{PTYPE}"] = offsets
            f[f"Cells/Counts/{PTYPE}"] = counts

            write_metadata(f, redshift)

            dm = f.create_group(PTYPE)
            set_unit_attrs(dm.create_dataset("Coordinates", data=pos[in_file]), 1, 1)
            set_unit_attrs(dm.create_dataset("ParticleIDs", data=ids[in_file]), 0, 0)

            # add velocities [km/s]
            velocities = dm.create_dataset("Velocities", data=pos[in_file] - centres[cell[in_file]])
            set_unit_attrs(velocities, 1, 0)
            velocities.attrs["U_t exponent"] = [-1.0]


def write_soap_catalogue(filename, snap_nr, halo_index, halo_centre):
    """
    Write a fake SOAP catalogue holding the halo centres [comoving Mpc] and their catalogue indices,
    read with lightcone_io's SOAPCatalogue.
    """
    redshift = OUTPUT_REDSHIFTS[snap_nr]
    filename.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(filename, "w") as f:
        write_metadata(f, redshift)
        set_unit_attrs(
            f.create_dataset("InputHalos/HaloCentre", data=halo_centre), 1, 1, conversion=MPC_CM / (1.0 + redshift)
        )
        set_unit_attrs(f.create_dataset("InputHalos/HaloCatalogueIndex", data=halo_index), 0, 0, conversion=1.0)


def halo_positions(rng):
    """
    Random halo centres [Mpc] in the box, with some exactly on cell faces and at the origin of the box,
    where a halo and a particle could be put in different cells.
    """
    pos = rng.uniform(0, BOXSIZE, (NHALOS, 3))
    pos[: NEDGE // 2] = rng.integers(0, NCELLS_AXIS, (NEDGE // 2, 3)) * CELL_SIZE
    pos[NEDGE // 2, :] = 0.0
    pos[NEDGE // 2 + 1 : NEDGE, 0] = rng.integers(0, NCELLS_AXIS, NEDGE - NEDGE // 2 - 1) * CELL_SIZE
    return pos


def redshift_at_distance(r):
    """
    Redshift at comoving distances r [Mpc] from the observer, interpolated on a fine grid.
    """
    z_grid = np.linspace(0, 0.5, 20001)
    r_grid = Cosmology.COSMO.comoving_distance(z_grid).to_value("Mpc")
    return np.interp(r, r_grid, z_grid)


def lattice_positions():
    """
    Positions [Mpc] of a uniform lattice filling the box, offset by half a spacing from the box faces.
    """
    n = int(round(BOXSIZE / LATTICE_SPACING))
    return (np.indices((n,) * 3).reshape(3, -1).T + 0.5) * LATTICE_SPACING


class Cosmology:
    """
    Stand in for swiftlet.cosmology.SnapshotCosmology, the fake snapshots only have minimal metadata.
    """

    COSMO = astropy_cosmology.FlatLambdaCDM(H0=68, Om0=0.3)

    def __init__(self, filename):
        pass

    @classmethod
    def from_simulation(cls, simulation):
        return cls(simulation.snapshot_file(simulation.z0_snapshot))

    @classmethod
    def from_path(cls, path):
        return cls(path)


def merge_cells(offsets, lengths):
    """
    Merge the index ranges of cells that are adjacent in a file, for when lightcone_io is not available.
    """
    order = np.argsort(offsets)
    merged_offsets, merged_lengths = [], []
    for offset, length in zip(np.asarray(offsets)[order], np.asarray(lengths)[order]):
        if length == 0:
            continue
        if merged_offsets and merged_offsets[-1] + merged_lengths[-1] == offset:
            merged_lengths[-1] += length
        else:
            merged_offsets.append(offset)
            merged_lengths.append(length)
    return np.array(merged_offsets, dtype=int), np.array(merged_lengths, dtype=int)


def write_fake_runs(run_dir):
    """
    Write the fake simulations to run_dir.

    Returns the SOAP catalogue filename format of the halo simulation.
    """
    # fake halo simulation: one particle at the centre of each halo, with the halo's catalogue index as its ID.
    # As in SOAP the index is only unique within a snapshot: every snapshot's haloes are numbered from 0
    halo_dir = run_dir / BOX_RES / HALO_SIM
    halo_dir.mkdir(parents=True, exist_ok=True)

    # SWIFTLET reads a simulation's output redshifts from the output_list.txt in its directory
    write_output_list(halo_dir / OUTPUT_LIST_NAME, OUTPUT_REDSHIFTS)

    for snap_nr in SNAPSHOTS:
        pos = halo_positions(np.random.default_rng(snap_nr))
        index = np.arange(NHALOS)
        # make it more realistic by having repeats per snapshot. Now start indexing without offset or reliance on
        # snapshot number.
        write_snapshot(halo_dir / "snapshots" / f"flamingo_{snap_nr:04d}", snap_nr, index, pos)
        write_soap_catalogue(halo_dir / "SOAP" / f"halo_properties_{snap_nr:04d}.hdf5", snap_nr, index, pos)

    # lattice simulation: the same lattice in every snapshot
    lattice_dir = run_dir / BOX_RES / LATTICE_SIM
    lattice_dir.mkdir(parents=True, exist_ok=True)

    write_output_list(lattice_dir / OUTPUT_LIST_NAME, OUTPUT_REDSHIFTS)

    pos = lattice_positions()
    for snap_nr in SNAPSHOTS:
        write_snapshot(lattice_dir / "snapshots" / f"flamingo_{snap_nr:04d}", snap_nr, np.arange(len(pos)), pos)
        write_soap_catalogue(
            lattice_dir / "SOAP" / f"halo_properties_{snap_nr:04d}.hdf5", snap_nr, np.arange(len(pos)), pos
        )
    return soap_format(run_dir)


def soap_format(run_dir, sim_name=HALO_SIM):
    """
    SOAP catalogue filename format of a fake simulation in run_dir, by default the halo simulation.
    """
    return str(run_dir / BOX_RES / sim_name / "SOAP" / "halo_properties_{snap_nr:04d}.hdf5")


def patch_snapshot_lightcone(patch, run_dir):
    """
    Point SnapshotLightcone at the fake simulations in run_dir.

    :param  patch:      used to make the changes, undone with patch.undo()
    :type   patch:      pytest.MonkeyPatch
    :param  run_dir:    directory the fake simulations were written to
    :type   run_dir:    pathlib.Path
    """

    patch.setattr(snapshot_lightcone, "SnapshotCosmology", Cosmology)
    if not callable(snapshot_lightcone.merge_cells):
        patch.setattr(snapshot_lightcone, "merge_cells", merge_cells)

    # FLAMINGO simulations are looked for in <SWIFTLET_FLAMINGO_DIR>/<box_res>/<sim_name>
    patch.setenv("SWIFTLET_FLAMINGO_DIR", str(run_dir))


# 'run' fake SWIFT simulations,
# i.e. place fake particles in snapshot and SOAP catalogue and write ID values


@pytest.fixture(scope="module")
def fake_run_dir(tmp_path_factory):
    """
    Write the fake simulations and point SnapshotLightcone at them.

    Returns the directory of the fake simulations.
    """
    run_dir = tmp_path_factory.mktemp("runs")
    write_fake_runs(run_dir)
    patch = pytest.MonkeyPatch()
    patch_snapshot_lightcone(patch, run_dir)
    yield run_dir
    patch.undo()


@pytest.fixture(scope="module")
def fake_runs(fake_run_dir):
    """
    The fake simulations, see fake_run_dir.

    Returns the SOAP catalogue filename format of the halo simulation.
    """
    return soap_format(fake_run_dir)


def new_lightcone(sim_name, beam_vector, orientation_lock, ang_radius_deg=None, **kwargs):
    """
    SnapshotBeam along beam_vector, or SnapshotAllSky if beam_vector is None, using a fake simulation.
    """
    # suite base directory given by SWIFTLET_FLAMINGO_DIR, which points at the fake simulations
    simulation = Simulation.from_label(BOX_RES, sim_name)
    if kwargs.get("ang_side_length_deg") is not None:
        return snapshot_lightcone.SnapshotSquareBeam(
            simulation, beam_vector=beam_vector, verbose=0, orientation_lock=orientation_lock, **kwargs
        )
    kwargs.pop("ang_side_length_deg", None)

    if beam_vector is None:
        return snapshot_lightcone.SnapshotAllSky(simulation, verbose=0, orientation_lock=orientation_lock, **kwargs)
    return snapshot_lightcone.SnapshotBeam(
        simulation,
        beam_vector=beam_vector,
        ang_radius_deg=ang_radius_deg,
        verbose=0,
        orientation_lock=orientation_lock,
        **kwargs,
    )


def sorted_rows(snap_nr, ids, coords, a, edge):
    """
    Rows of (snapshot, ID, position, expansion factor), sorted so two sets of rows can be compared.
    If edge, only the rows of the haloes on cell faces, otherwise only the rest.
    """
    keep = (ids < NEDGE) == edge  # updated to match new halo id's without offsets
    snap_nr, ids, coords, a = snap_nr[keep], ids[keep], coords[keep], a[keep]
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0], ids, snap_nr))
    return snap_nr[order], ids[order], coords[order], a[order]


def place_halos_and_particles(
    halo_format, beam_vector, ang_radius_deg, redshift_range, orientation_lock, edge, **lightcone_kwargs
):
    """
    Place the haloes and the particles at their centres in a lightcone shell.

    Returns the sorted rows of the haloes and of the particles, see sorted_rows.
    """
    # define lightcone for testing
    lightcone = new_lightcone(
        HALO_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg, **lightcone_kwargs
    )
    # get haloes for testing lightcone
    halos = lightcone.place_halos_in_shell(redshift_range, halo_format=halo_format)
    # get particles for testing lightcone
    particles = lightcone.place_snapshot_particles_in_shell(
        redshift_range,
        property_names=["ParticleIDs", "Coordinates"],
        particle_types=PTYPE,
    )[PTYPE]

    # corresponding sorted rows for particles and haloes
    halo_rows = sorted_rows(
        halos["Lightcone/SnapshotNumber"].value.astype(int),
        halos["InputHalos/HaloCatalogueIndex"].value.astype(int),
        halos["Lightcone/HaloCentre"].to_value("Mpc"),
        halos["Lightcone/ExpansionFactor"].value,
        edge,
    )
    particle_rows = sorted_rows(
        particles["SnapshotNumber"].value.astype(int),
        particles["ParticleIDs"].value.astype(int),
        particles["Coordinates"].to_value("Mpc"),
        particles["ExpansionFactors"].value,
        edge,
    )

    return halo_rows, particle_rows


def assert_same_rows(halo_rows, particle_rows):
    """
    The haloes and particles come from the same snapshots, with the same IDs, positions and expansion factors.
    """
    np.testing.assert_array_equal(halo_rows[0], particle_rows[0])
    np.testing.assert_array_equal(halo_rows[1], particle_rows[1])
    np.testing.assert_allclose(halo_rows[2], particle_rows[2], atol=1e-6)
    np.testing.assert_allclose(halo_rows[3], particle_rows[3], rtol=1e-10)


# params for lightcone beam tests

LIGHTCONES = [
    pytest.param((0, 0, 1), 20.0, (0.05, 0.25), id="beam_z_axis"),
    pytest.param((1, 2, 3), 15.0, (0.05, 0.25), id="beam_off_axis"),
    pytest.param(None, None, (0.1, 0.2), id="all_sky"),
]


@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
@pytest.mark.parametrize("beam_vector, ang_radius_deg, redshift_range", LIGHTCONES)
def test_halos_placed_as_particles_at_their_centres(
    fake_runs, beam_vector, ang_radius_deg, redshift_range, orientation_lock
):
    """
    Haloes read from SOAP catalogues are placed in the lightcone exactly as particles at the same positions in the
    snapshots: from the same snapshots, at the same lightcone positions and expansion factors, each the same
    number of times.
    """
    halo_rows, particle_rows = place_halos_and_particles(
        fake_runs, beam_vector, ang_radius_deg, redshift_range, orientation_lock, edge=False
    )
    assert len(halo_rows[0]) > 0
    assert_same_rows(halo_rows, particle_rows)

    # every halo is in the shell, and in the beam
    r = np.linalg.norm(halo_rows[2], axis=1)
    r_min, r_max = Cosmology.COSMO.comoving_distance(redshift_range).to_value("Mpc")
    assert np.all((r >= r_min - 1e-6) & (r <= r_max + 1e-6))
    if beam_vector is not None:
        cos_angle = halo_rows[2] @ (np.asarray(beam_vector) / np.linalg.norm(beam_vector)) / r
        assert np.all(cos_angle >= np.cos(np.deg2rad(ang_radius_deg)) - 1e-9)


@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
@pytest.mark.parametrize("beam_vector, ang_radius_deg, redshift_range", LIGHTCONES)
def test_halos_on_cell_faces_placed_as_particles(
    fake_runs, beam_vector, ang_radius_deg, redshift_range, orientation_lock
):
    """
    Place the centre of halos on the edges and/or faces of the snapshot box tiles.
    Ensure that both particles and halos have:
        1) the same re-orientation for edge cases.
        2) are not wrapped around the tile, but instead remain on the tiles face.
    """
    halo_rows, particle_rows = place_halos_and_particles(
        fake_runs, beam_vector, ang_radius_deg, redshift_range, orientation_lock, edge=True
    )
    assert len(halo_rows[0]) > 0
    assert_same_rows(halo_rows, particle_rows)


@pytest.mark.parametrize("orientation_lock", [None, "cube"])
@pytest.mark.parametrize("beam_vector, ang_radius_deg, redshift_range", LIGHTCONES)
def test_halos_read_in_chunks_as_whole(fake_runs, beam_vector, ang_radius_deg, redshift_range, orientation_lock):
    """
    Test that reading the SOAP catalogues in chunks places the same haloes, in the same order as when reading them
    whole catalogue.
    Test in serial and for any chunk size.
    """
    lightcone = new_lightcone(HALO_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg)
    whole = lightcone.place_halos_in_shell(redshift_range, halo_format=fake_runs)
    assert len(whole["Lightcone/SnapshotNumber"]) > 0

    for chunk_size in (333, NHALOS - 1, 10 * NHALOS):
        chunked = lightcone.place_halos_in_shell(redshift_range, soap_chunk_size=chunk_size, halo_format=fake_runs)
        assert set(chunked) == set(whole)

        for name in whole:
            assert chunked[name].units == whole[name].units, name
            np.testing.assert_array_equal(
                chunked[name].value, whole[name].value, err_msg=f"{name}, chunks of {chunk_size}"
            )

        assert chunked.metadata == whole.metadata


def test_halos_with_mpi_communicator_as_serial(fake_runs):
    """
    With one MPI rank test that the SOAP catalogues are shared out in pieces, as particle files are, and the
    same haloes are placed, in the same order, as in serial, for reading the catalogue whole or via chunks.
    """
    MPI = pytest.importorskip("mpi4py.MPI")
    lightcone = new_lightcone(HALO_SIM, None, "cube")
    serial = lightcone.place_halos_in_shell((0.1, 0.2), halo_format=fake_runs)
    for chunk_size in (None, 333):
        with_mpi = lightcone.place_halos_in_shell(
            (0.1, 0.2), soap_chunk_size=chunk_size, comm=MPI.COMM_SELF, halo_format=fake_runs
        )

        # the communicator is not kept for the next call
        assert lightcone._log_rank is None

        for name in serial:
            np.testing.assert_array_equal(with_mpi[name].value, serial[name].value, err_msg=name)


def test_angular_radius_checked(fake_runs):
    """
    Test that the shared methods of Beam and AllSky handle angular radius correctly.
    AllSky should ignore it whilst Beam should use the radius.
    """

    redshift_range = (0.05, 0.07)

    with pytest.raises(TypeError, match="SnapshotBeam needs an angular radius"):
        new_lightcone(sim_name=HALO_SIM, beam_vector=(0, 0, 1), orientation_lock=None)

    # test that the radius is set and checked at the same time as the beam vector

    with pytest.raises(ValueError, match="exceeds the maximum radius"):
        new_lightcone(HALO_SIM, (0, 0, 1), None, ang_radius_deg=snapshot_lightcone.MAX_BEAM_ANG_RADIUS_DEG + 1)

    with pytest.raises(TypeError, match="SnapshotAllSky"):
        snapshot_lightcone.SnapshotAllSky(
            boxsize_resolution=BOX_RES, simulation_name=HALO_SIM, ang_radius_deg=10.0, verbose=0
        )

    beam = new_lightcone(HALO_SIM, (0, 0, 1), None, ang_radius_deg=10.0)
    assert beam.ang_radius_deg == 10.0
    assert beam.lightcone_metadata(redshift_range)["ang_radius_deg"] == 10.0

    # test radius metadata is found for haloes

    halos = beam.place_halos_in_shell(redshift_range, halo_format=fake_runs)
    assert halos.metadata["ang_radius_deg"] == 10.0

    all_sky = new_lightcone(sim_name=HALO_SIM, beam_vector=None, orientation_lock=None)

    with pytest.raises(TypeError, match="needs property_names"):
        all_sky.place_snapshot_particles_in_shell(redshift_range, property_names=None, particle_types=PTYPE)

    # without the radius, by position as before
    numb_files, _ = all_sky.gather_files(PTYPE, redshift_range)
    assert numb_files > 0
    assert len(all_sky.place_halos_in_shell(redshift_range, halo_format=fake_runs)["Lightcone/SnapshotNumber"]) > 0


def test_serial_after_mpi(fake_runs):
    """
    Test that a serial gather_files and place_file_in_shell work after placing particles with MPI.
    The communicator of a call is not kept for the next.
    """
    MPI = pytest.importorskip("mpi4py.MPI")
    lightcone = new_lightcone(HALO_SIM, None, None)
    with_mpi = lightcone.place_snapshot_particles_in_shell(
        (0.05, 0.15), ["ParticleIDs"], particle_types=PTYPE, comm=MPI.COMM_SELF
    )[PTYPE]
    numb_files, _ = lightcone.gather_files(PTYPE, (0.05, 0.15))
    assert lightcone._log_rank is None
    file_by_file = sum(
        len(lightcone.place_file_in_shell(i, PTYPE, ["ParticleIDs"]).get("ParticleIDs", [])) for i in range(numb_files)
    )
    assert file_by_file == len(with_mpi["ParticleIDs"])


@pytest.mark.parametrize("beam_vector, ang_radius_deg", [(None, None), ((1, 2, 3), 20.0)], ids=["all_sky", "beam"])
def test_snapshot_to_lightcone(fake_runs, beam_vector, ang_radius_deg):
    """
    Test that snapshot_to_lightcone needs the tile, and moves the particles of a snapshot to where the lightcone places
    them.
    """
    lightcone = new_lightcone(HALO_SIM, beam_vector, "cube", ang_radius_deg=ang_radius_deg)

    with pytest.raises(TypeError, match="tile"):
        lightcone.snapshot_to_lightcone(76, np.zeros((1, 3)))

    placed = lightcone.place_snapshot_particles_in_shell((0.05, 0.15), ["ParticleIDs"], particle_types=PTYPE)[PTYPE]
    snap_nr = placed["SnapshotNumber"].value.astype(int)
    ids = placed["ParticleIDs"].value.astype(int)
    coords = placed["Coordinates"].to_value("Mpc")

    # where snapshot_to_lightcone moves each particle, in every tile its snapshot fills
    moved_to = {}

    for record in lightcone.last_shell.pieces:
        box_ids, box_pos = read_fake_snapshot(HALO_SIM, record.snap_nr)
        moved = lightcone.snapshot_to_lightcone(record.snap_nr, box_pos, tile=record.tile)

        assert moved.shape == box_pos.shape

        for particle_id, position in zip(box_ids.tolist(), moved):
            moved_to.setdefault((record.snap_nr, particle_id), []).append(position)

    # every particle placed is at one of them
    assert len(ids) > 0

    for n, particle_id, position in zip(snap_nr, ids, coords):
        assert np.min(np.linalg.norm(np.array(moved_to[(n, particle_id)]) - position, axis=1)) < 1e-6


def test_cell_data_kept_for_the_last_shell(fake_runs):
    """
    Test that the cell metadata kept is that of the snapshots of the last shell gathered, so it doesn't grow with the
    number of shells placed.

    The cell metadata should be kept between calls for the snapshots the next shell uses, dropped for the others and
    freed by clear_cache.
    """
    lightcone = new_lightcone(HALO_SIM, (1, 2, 3), "cube", ang_radius_deg=20.0)
    lightcone.gather_files(PTYPE, (0.05, 0.15))
    assert set(lightcone.last_shell.cell_data) == {74, 75, 76}

    lightcone.place_file_in_shell(0, PTYPE, ["ParticleIDs"])
    lightcone.gather_files(PTYPE, (0.15, 0.25))
    assert set(lightcone.last_shell.cell_data) == {72, 73, 74}  # 74 kept, 75 and 76 dropped

    placed = lightcone.place_snapshot_particles_in_shell((0.25, 0.35), ["ParticleIDs"], particle_types=PTYPE)
    assert len(placed[PTYPE]["ParticleIDs"]) > 0
    assert set(lightcone.last_shell.cell_data) == set(lightcone.last_shell.snapshots.tolist())

    # the haloes read the box and cells from one snapshot, and keep only those of their shell's snapshots
    lightcone.place_halos_in_shell((0.05, 0.15), halo_format=fake_runs)
    shell = lightcone.last_shell
    assert shell.cell_snapshot in shell.cell_data
    assert set(shell.cell_data) <= set(shell.snapshots.tolist()) | {shell.cell_snapshot}
    assert len(lightcone.place_halos_in_shell((0.05, 0.15), halo_format=fake_runs)["Lightcone/SnapshotNumber"]) > 0

    # snapshot_to_lightcone works for any snapshot, without keeping what it reads
    kept = set(lightcone.last_shell.cell_data)
    moved = lightcone.snapshot_to_lightcone(70, np.zeros((1, 3)), tile=(0, 0, 0))
    assert moved.shape == (1, 3) and set(lightcone.last_shell.cell_data) == kept

    lightcone.clear_cache()
    assert lightcone.last_shell.cell_data == {}
    assert len(lightcone.place_halos_in_shell((0.05, 0.15), halo_format=fake_runs)["Lightcone/SnapshotNumber"]) > 0


def test_cell_data_read_once_across_calls(fake_runs):
    """
    Test that a snapshot's cell metadata is read once while consecutive calls use it, again after clear_cache, and that
    reusing it changes nothing else.
    """
    from read_counter import ReadCounter

    lightcone = new_lightcone(HALO_SIM, None, "cube")
    with ReadCounter() as first:
        placed = lightcone.place_snapshot_particles_in_shell((0.1, 0.2), ["ParticleIDs"], particle_types=PTYPE)[PTYPE]

    snapshots = set(lightcone.last_shell.snapshots.tolist())
    assert first.totals(ReadCounter.cell_datasets)["files"] == len(snapshots)

    with ReadCounter() as again:
        same = lightcone.place_snapshot_particles_in_shell((0.1, 0.2), ["ParticleIDs"], particle_types=PTYPE)[PTYPE]
        lightcone.place_halos_in_shell((0.1, 0.2), halo_format=fake_runs)

    assert again.totals(ReadCounter.cell_datasets)["requests"] == 0
    np.testing.assert_array_equal(np.sort(same["ParticleIDs"].value), np.sort(placed["ParticleIDs"].value))

    # the next shell shares a snapshot with this one: only its other snapshots are read
    with ReadCounter() as next_shell:
        lightcone.gather_files(PTYPE, (0.2, 0.3))

    new_snapshots = set(lightcone.last_shell.snapshots.tolist())
    assert new_snapshots & snapshots
    assert next_shell.totals(ReadCounter.cell_datasets)["files"] == len(new_snapshots - snapshots)

    lightcone.clear_cache()
    with ReadCounter() as cleared:
        lightcone.gather_files(PTYPE, (0.2, 0.3))

    assert cleared.totals(ReadCounter.cell_datasets)["files"] == len(new_snapshots)


@pytest.mark.parametrize("shell_z", [(0.0, 0.06), (0.05, 0.15), (0.1, 0.35)])
def test_particles_and_halos_choose_the_same_snapshots(fake_runs, shell_z):
    """
    Test that particles and haloes choose the same snapshots for the same shell, with and without use_snapshots.
    """
    lightcone = new_lightcone(HALO_SIM, None, "cube")
    for use_snapshots in (None, [72, 73, 74, 75, 76, 77]):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", snapshot_lightcone.SnapshotGapWarning)
            lightcone.gather_files(PTYPE, shell_z, use_snapshots=use_snapshots)
            particles = lightcone.last_shell.snapshots.tolist()

            lightcone.gather_halo_catalogues(shell_z, use_snapshots=use_snapshots, halo_format=fake_runs)
            halos = lightcone.last_shell.snapshots.tolist()

        assert len(particles) > 0
        assert halos == particles, use_snapshots


def test_each_call_has_its_own_read_state(fake_runs):
    """
    Test that each gather step: 1) makes its own record of what it found, 2) that a later call doesn't change it and 3)
    that nothing else in a call is kept on the lightcone.
    """
    lightcone = new_lightcone(HALO_SIM, (1, 2, 3), "cube", ang_radius_deg=20.0)

    numb_files, files = lightcone.gather_files(PTYPE, (0.05, 0.15))
    first = lightcone.last_shell

    # test first location, content of files, selected cells and snapshots + files
    assert isinstance(first, snapshot_lightcone.ShellRead)
    assert (first.ptype, first.shell_z, first.plans) == (PTYPE, (0.05, 0.15), files) and numb_files == len(files) > 0
    assert set(first.tile_cells) == {(piece.snap_nr, piece.tile) for piece in first.pieces}
    assert {spec.snap_nr for spec in files} <= set(first.snapshots.tolist())

    lightcone.gather_halo_catalogues((0.15, 0.25), halo_format=fake_runs)

    assert isinstance(lightcone.last_shell, snapshot_lightcone.HaloShellRead)
    assert first.shell_z == (0.05, 0.15) and first.plans == files

    # the files placed one at a time are those of the last gather_files, and of its particle type
    with pytest.raises(ValueError, match="must call gather_files"):
        lightcone.place_file_in_shell(0, PTYPE, ["ParticleIDs"])

    lightcone.gather_files(PTYPE, (0.05, 0.15))
    with pytest.raises(ValueError, match=f"files of {PTYPE}, not PartType0"):
        lightcone.place_file_in_shell(0, "PartType0", ["ParticleIDs"])

    for name in ("comm", "comm_rank", "comm_size", "redistribute", "particle_data", "snapshots_to_read"):
        assert not hasattr(lightcone, name), name


def test_no_halos_without_snapshots_in_the_shell(fake_runs):
    """
    Test that all haloes have a snapshot number.
    No snapshot in the shell, no catalogue is gathered and no halo placed, in serial and with MPI.
    """
    MPI = pytest.importorskip("mpi4py.MPI")
    lightcone = new_lightcone(HALO_SIM, (0, 0, 1), None, ang_radius_deg=10.0)
    far_snapshot = SNAPSHOTS[0]  # the highest redshift, outside the shell
    assert lightcone.gather_halo_catalogues((0.0, 0.01), use_snapshots=[far_snapshot], halo_format=fake_runs) == []
    assert lightcone.gather_halo_catalogues((0.0, 0.01), use_snapshots=[far_snapshot], halo_format=fake_runs) == []

    for comm in (None, MPI.COMM_SELF):
        halos = lightcone.place_halos_in_shell(
            (0.0, 0.01), use_snapshots=[far_snapshot], comm=comm, halo_format=fake_runs
        )

        assert all(len(values) == 0 for values in halos.values())
        assert halos["Lightcone/HaloCentre"].shape == (0, 3)


# tests for when snapshots are missing
class hidden:
    """
    Context manager hiding a file or directory of the fake simulations (renaming it), and restoring it on exit.
    """

    def __init__(self, path):
        self.path = Path(path)
        self.hidden_path = self.path.with_name("hidden_" + self.path.name)

    def __enter__(self):
        self.path.rename(self.hidden_path)
        return self

    def __exit__(self, *exc):
        self.hidden_path.rename(self.path)


def snapshot_dir(fake_run_dir, sim_name, snap_nr):
    """
    Directory of a snapshot of a fake simulation.
    """
    return fake_run_dir / BOX_RES / sim_name / "snapshots" / f"flamingo_{snap_nr:04d}"


def test_missing_snapshot_filled_with_a_warning(fake_run_dir, fake_runs):
    """
    If the z = 0 snapshot is missing, test that the next snapshot (0.05 higher in redshift) fills the missing redshift
    range and gives with a warning. Additionally ensure that every point of the lattice in the shell is still placed
    exactly once.
    """
    redshift_range, beam_vector, ang_radius_deg = (0.0, 0.06), (0, 0, 1), 25.0
    with hidden(snapshot_dir(fake_run_dir, LATTICE_SIM, 77)):
        lightcone = new_lightcone(LATTICE_SIM, beam_vector, None, ang_radius_deg=ang_radius_deg)

        gap = "snapshots \\[77\\] are missing.*snapshot 77 by 76"
        with pytest.warns(snapshot_lightcone.SnapshotGapWarning, match=gap):
            particles = place_particles(lightcone, redshift_range)

    snap_nr, ids, coords = particle_rows(particles)
    assert set(snap_nr.tolist()) == {76}
    r_range = [Cosmology.COSMO.comoving_distance(z).to_value("Mpc") for z in redshift_range]
    expected = np.unique(lattice_index(lattice_in_shell(*r_range, beam_vector, ang_radius_deg)), axis=0)
    placed, counts = np.unique(lattice_index(coords), axis=0, return_counts=True)
    assert np.all(counts == 1)
    np.testing.assert_array_equal(placed, expected)


def test_missing_snapshot_with_large_spacing_fails_early(fake_run_dir, fake_runs):
    """
    Test that without snapshot 73, its neighbours are 0.1 apart in redshift: the shell is not filled
    and nothing is read.
    """
    with hidden(snapshot_dir(fake_run_dir, LATTICE_SIM, 73)):
        lightcone = new_lightcone(LATTICE_SIM, (0, 0, 1), None, ang_radius_deg=25.0)

        with pytest.raises(ValueError, match="redshift spacing between snapshots is too large.*\\[73\\] are missing"):
            lightcone.gather_files(PTYPE, (0.05, 0.3))

        assert lightcone.last_shell is None

        # a shell the missing snapshot does not fill is not affected
        numb_files, _ = lightcone.gather_files(PTYPE, (0.0, 0.1))
        assert numb_files > 0


def test_missing_snapshot_given_with_use_snapshots(fake_run_dir, fake_runs):
    """
    Test that a missing snapshot given with use_snapshots fails with the file missing, and the gaps left are
    warned about but not filled.
    """
    with hidden(snapshot_dir(fake_run_dir, LATTICE_SIM, 73)):
        lightcone = new_lightcone(LATTICE_SIM, (0, 0, 1), None, ang_radius_deg=25.0)

        with pytest.raises(FileNotFoundError, match="snapshot files of snapshots \\[73\\] are missing"):
            lightcone.gather_files(PTYPE, (0.05, 0.3), use_snapshots=[72, 73, 74])

    lightcone = new_lightcone(LATTICE_SIM, (0, 0, 1), None, ang_radius_deg=25.0)

    with pytest.warns(snapshot_lightcone.SnapshotGapWarning, match="0.175 < z < 0.225 \\(snapshot 73\\)"):
        lightcone.gather_files(PTYPE, (0.05, 0.3), use_snapshots=[71, 72, 74, 75, 76])

    assert 73 not in {plan.snap_nr for plan in lightcone.last_shell.plans}


def test_missing_soap_catalogue_filled_with_a_warning(fake_run_dir, fake_runs):
    """
    Without the SOAP catalogue at z = 0, test that the next snapshots catalogue fills the missing redshifts, with
    a warning, and the box and cells are read from the snapshot files, which are all there.
    """
    with hidden(fake_runs.format(snap_nr=77)):
        lightcone = new_lightcone(HALO_SIM, (0, 0, 1), None, ang_radius_deg=25.0)

        with pytest.warns(snapshot_lightcone.SnapshotGapWarning, match="SOAP catalogues of snapshots \\[77\\]"):
            halos = lightcone.place_halos_in_shell((0.0, 0.06), halo_format=fake_runs)

    assert len(halos["Lightcone/SnapshotNumber"]) > 0
    assert set(halos["Lightcone/SnapshotNumber"].value.astype(int).tolist()) == {76}
    assert lightcone.last_shell.cell_snapshot == 76


def lattice_with_snipshots(tmp_path, snipshots):
    """
    The fake simulations lattice, with an output list marking the given outputs as snipshots.
    """
    simulation = Simulation.from_label(BOX_RES, LATTICE_SIM)
    selection = ["Snipshot" if n in snipshots else "Snapshot" for n in range(len(OUTPUT_REDSHIFTS))]
    write_output_list(tmp_path / OUTPUT_LIST_NAME, OUTPUT_REDSHIFTS, selection)
    return simulation.with_paths(output_list=str(tmp_path / OUTPUT_LIST_NAME))


@pytest.mark.parametrize("kind", ["particles", "halos"])
def test_skip_snipshots(fake_run_dir, fake_runs, tmp_path, monkeypatch, kind):
    """
    Test that skip_snipshots results in only snapshots being used and each lattice point is placed exactly once, no
    SnapshotGapWarning is given for the snipshots left out, and the metadata records it.
    """
    simulation = lattice_with_snipshots(tmp_path, snipshots={74, 76})
    np.testing.assert_array_equal(simulation.snipshots, [74, 76])
    redshift_range, beam_vector, ang_radius_deg = (0.0, 0.18), (0, 0, 1), 25.0

    def lightcone(skip):
        return snapshot_lightcone.SnapshotBeam(
            simulation, beam_vector=beam_vector, ang_radius_deg=ang_radius_deg, verbose=0, skip_snipshots=skip
        )

    # without the snipshots the snapshots are 0.1 apart: the default limit stops it before anything is read
    with pytest.raises(ValueError, match="snipshots are skipped"):
        lightcone(True).gather_files(PTYPE, redshift_range)

    monkeypatch.setenv("SWIFTLET_MAX_SNAPSHOT_SPACING", "0.15")
    skipping = lightcone(True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        rows = place_lattice(skipping, redshift_range, kind, fake_run_dir)
    assert not [w for w in caught if issubclass(w.category, snapshot_lightcone.SnapshotGapWarning)]

    snap_nr, _, coords = rows
    assert set(snap_nr.tolist()) <= {73, 75, 77} and 75 in snap_nr and 77 in snap_nr
    r_range = [Cosmology.COSMO.comoving_distance(z).to_value("Mpc") for z in redshift_range]
    expected = np.unique(lattice_index(lattice_in_shell(*r_range, beam_vector, ang_radius_deg)), axis=0)
    placed, counts = np.unique(lattice_index(coords), axis=0, return_counts=True)
    assert np.all(counts == 1)
    np.testing.assert_array_equal(placed, expected)
    assert skipping.lightcone_metadata(redshift_range)["skip_snipshots"] is True

    # keeping them, the snipshots fill their own redshifts
    keeping = lightcone(False)
    with pytest.warns(UserWarning, match="above the default"):  # the limit set above
        assert {74, 76} <= set(place_lattice(keeping, redshift_range, kind, fake_run_dir)[0].tolist())
    assert keeping.lightcone_metadata(redshift_range)["skip_snipshots"] is False


def test_skip_snipshots_with_use_snapshots_and_without_snipshots(fake_run_dir, fake_runs, tmp_path):
    """
    Test that a snipshot given with use_snapshots fails when the snipshots are skipped, and that skip_snipshots
    changes nothing for a simulation whose output list has no snipshots.
    """
    simulation = lattice_with_snipshots(tmp_path, snipshots={76})
    lightcone = snapshot_lightcone.SnapshotBeam(
        simulation, beam_vector=(0, 0, 1), ang_radius_deg=25.0, verbose=0, skip_snipshots=True
    )
    with pytest.raises(ValueError, match="use_snapshots gives snipshots \\[76\\]"):
        lightcone.gather_files(PTYPE, (0.0, 0.1), use_snapshots=[75, 76, 77])

    flamingo = Simulation.from_label(BOX_RES, LATTICE_SIM)
    assert flamingo.output_selection is None and len(flamingo.snipshots) == 0
    rows = {}
    for skip in (False, True):
        beam = snapshot_lightcone.SnapshotBeam(
            flamingo, beam_vector=(0, 0, 1), ang_radius_deg=25.0, verbose=0, skip_snipshots=skip
        )
        rows[skip] = particle_rows(place_particles(beam, (0.0, 0.12)))
    assert_same_particles(rows[False], rows[True])


def lattice_without_velocities_in(fake_run_dir, tmp_path, snap_nr, snipshots):
    """
    A copy of the lattice simulation's snapshots without Velocities in one output, with an output list marking the
    given outputs as snipshots.
    """
    snapshots = tmp_path / "snapshots"
    shutil.copytree(fake_run_dir / BOX_RES / LATTICE_SIM / "snapshots", snapshots)
    for filename in (snapshots / f"flamingo_{snap_nr:04d}").glob("*.hdf5"):
        with h5py.File(filename, "r+") as f:
            del f[PTYPE]["Velocities"]
    return lattice_with_snipshots(tmp_path, snipshots).with_paths(
        snapshot_format=str(snapshots / "flamingo_{snap_nr:04d}" / "flamingo_{snap_nr:04d}.{file_nr}.hdf5")
    )


def place_velocities(simulation, **kwargs):
    """Returns the rows (snapshot, ID, position) and velocities of the lattice placed in a beam to z = 0.12, sorted."""
    beam = snapshot_lightcone.SnapshotBeam(simulation, beam_vector=(1, 2, 3), ang_radius_deg=25.0, verbose=0, **kwargs)
    particles = beam.place_snapshot_particles_in_shell(
        (0.0, 0.12), property_names=["ParticleIDs", "Coordinates", "Velocities"], particle_types=PTYPE
    )[PTYPE]
    return particle_rows(particles, velocities=True), beam


def test_snapshot_only_properties(fake_run_dir, fake_runs, tmp_path):
    """
    Test that the particles of every snipshot get the fill value of a snapshot only property, whether the snipshot has
    the property or not, and the snapshots are read as usual.
    """
    (snap_nr, ids, coords, velocities), _ = place_velocities(Simulation.from_label(BOX_RES, LATTICE_SIM))
    assert {75, 76, 77} <= set(snap_nr.tolist())

    snipshot_sim = lattice_without_velocities_in(fake_run_dir, tmp_path / "snipshot", 76, snipshots={75, 76})
    with pytest.raises(ValueError, match="Velocities not found \\(snipshot 76: give \\('Velocities', fill value\\)"):
        place_velocities(snipshot_sim)

    for fill in (-1, np.nan):
        rows, beam = place_velocities(snipshot_sim, snapshot_only_properties=[("Velocities", fill)])
        assert_same_particles(rows[:3], (snap_nr, ids, coords))
        np.testing.assert_array_equal(beam.filled_snipshot_numbers(PTYPE, "Velocities"), [75, 76])
        filled = np.isin(rows[0], beam.filled_snipshot_numbers(PTYPE, "Velocities"))
        np.testing.assert_allclose(rows[3][~filled], velocities[~filled])
        assert beam.lightcone_metadata((0.0, 0.12))["snapshot_only_properties"] == [f"Velocities={fill}"]

        # the fill value is in the snapshot's units (converted above to km/s, where -1 is no longer -1)
        raw = beam.place_snapshot_particles_in_shell((0.0, 0.12), ["Velocities"], PTYPE)[PTYPE]
        in_snipshot = np.isin(raw["SnapshotNumber"].value, [75, 76])
        assert np.isin([75, 76], raw["SnapshotNumber"].value).all()
        np.testing.assert_array_equal(raw["Velocities"].value[in_snipshot], fill)
        assert np.all(np.isfinite(raw["Velocities"].value[~in_snipshot]))
        assert not np.any(raw["Velocities"].value[~in_snipshot] == fill)

    # a fill value an integer property can't hold is refused when it's needed
    for dtype, fill in ((np.int32, np.nan), (np.uint32, -1), (np.int64, 0.5)):
        _, beam = place_velocities(snipshot_sim, snapshot_only_properties=[("Velocities", fill)])
        beam._snapshot_only_templates[(PTYPE, "Velocities")] = (np.dtype(dtype), (3,), {})
        with pytest.raises(ValueError, match=f"Velocities is {np.dtype(dtype)}: its fill value can't be"):
            beam.place_snapshot_particles_in_shell((0.0, 0.12), ["Velocities"], PTYPE)

    # a snapshot (not a snipshot) without it is an error, as are properties every output has
    snapshot_sim = lattice_without_velocities_in(fake_run_dir, tmp_path / "snapshot", 76, snipshots=set())
    with pytest.raises(ValueError, match="not found in snapshot 76: a snapshot only property must be in the snapshots"):
        place_velocities(snapshot_sim, snapshot_only_properties=[("Velocities", -1)])
    with pytest.raises(ValueError, match="can't hold \\['Coordinates'\\]"):
        place_velocities(snapshot_sim, snapshot_only_properties=[("Coordinates", -1)])


@pytest.mark.parametrize(
    "given, error, match",
    [
        (["Velocities"], TypeError, "takes \\(property, fill value\\) pairs"),
        ([("Velocities",)], TypeError, "takes \\(property, fill value\\) pairs"),
        ([("Velocities", "-1")], TypeError, "fill value of Velocities must be a number"),
        ([("Velocities", True)], TypeError, "fill value of Velocities must be a number"),
        ([("Velocities", -1), ("Velocities", 0)], ValueError, "gives Velocities twice"),
        ([("SmoothingLengths", -1)], ValueError, "can't hold"),
    ],
)
def test_snapshot_only_properties_checked(given, error, match):
    """Test the (property, fill value) pairs of snapshot_only_properties are checked."""
    with pytest.raises(error, match=match):
        snapshot_lightcone._check_snapshot_only_properties(given)
    fills = snapshot_lightcone._check_snapshot_only_properties([("Temperatures", -1), ("Densities", np.nan)])
    assert list(fills) == ["Temperatures", "Densities"] and fills["Temperatures"] == -1 and np.isnan(fills["Densities"])


@pytest.mark.parametrize("kind", ["particles", "halos"])
@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
@pytest.mark.parametrize(
    "beam_vector, ang_radius_deg",
    [
        pytest.param(None, None, id="all_sky"),
        pytest.param((0, 0, 1), 30.0, id="beam_z_axis"),
        pytest.param((1, 2, 3), 30.0, id="beam_off_axis"),
    ],
)
def test_lattice_within_half_a_box_length(fake_run_dir, fake_runs, beam_vector, ang_radius_deg, orientation_lock, kind):
    """
    Place particles from a uniform lattive across the whole snapshot box into a lightcone redshift shell with a radius
    approx L/2. Therefore only the observer's box tile, [-L/2, L/2) along each axis, is within this shell.

    Test that regardless of the orientation, the particles placed in the lightcone must be
    points of the lattice,  centred on the observer, are within the shell (and the beam), only placed once and taken
    from the snapshot whose redshift range holds their distance from the observer.
    """
    lightcone = new_lightcone(LATTICE_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg)
    z_min, z_max = redshift_at_distance([R_MIN, R_MAX])
    snap_nr, ids, coords = place_lattice(lightcone, (z_min, z_max), kind, fake_run_dir)

    # the lattice centred on the observer, in the shell and the beam
    expected = lattice_positions() - 0.5 * BOXSIZE
    r_expected = np.linalg.norm(expected, axis=1)
    assert np.min(np.abs(r_expected - R_MAX)) > 1e-3 and np.min(np.abs(r_expected - R_MIN)) > 1e-3
    in_shell = (r_expected >= R_MIN) & (r_expected <= R_MAX)
    if beam_vector is not None:
        beam_vec = np.asarray(beam_vector) / np.linalg.norm(beam_vector)
        cos_angle = expected @ beam_vec / r_expected
        assert np.min(np.abs(cos_angle - np.cos(np.deg2rad(ang_radius_deg)))) > 1e-9
        in_shell &= cos_angle >= np.cos(np.deg2rad(ang_radius_deg))
    expected = expected[in_shell]

    # every point is on the lattice, inside the observer's tile, and each lattice point is placed exactly once
    assert len(coords) == len(expected)
    assert np.all(np.abs(coords) < 0.5 * BOXSIZE)
    lattice_idx = np.rint(coords / LATTICE_SPACING - 0.5).astype(int)
    np.testing.assert_allclose(coords, (lattice_idx + 0.5) * LATTICE_SPACING, atol=1e-6)
    expected_idx = np.rint(expected / LATTICE_SPACING - 0.5).astype(int)
    np.testing.assert_array_equal(np.unique(lattice_idx, axis=0), np.unique(expected_idx, axis=0))
    assert len(np.unique(lattice_idx, axis=0)) == len(lattice_idx)

    # each particle of a snapshot is placed at most once, as only one tile is used
    for snap in np.unique(snap_nr):
        snap_ids = ids[snap_nr == snap]
        assert len(np.unique(snap_ids)) == len(snap_ids)

    # several snapshots fill the shell, and each point comes from the one whose redshift range holds its distance
    # from the observer
    assert len(np.unique(snap_nr)) > 1, f"the points come from {len(np.unique(snap_nr))} snapshot"

    z = redshift_at_distance(np.linalg.norm(coords, axis=1))
    for snap in np.unique(snap_nr):
        z_lo, z_hi = snapshot_redshifts.snapshot_redshift_range(OUTPUT_REDSHIFTS, snap)
        assert np.all((z[snap_nr == snap] >= z_lo - 1e-6) & (z[snap_nr == snap] <= z_hi + 1e-6))


@pytest.mark.parametrize("use_numba", [True, False])
def test_reorientation_of_points_on_cell_faces(use_numba, monkeypatch):
    """
    Test that quarter turns, reflections and whole cell shifts map the points on the cell faces of a box onto
    cell faces again. Must be one to one, staying within [0, L] along each axis.
    The numba and numpy versions giving the same result.
    """
    box_structure = snapshot_lightcone.box_structure
    if use_numba and not box_structure._HAVE_NUMBA:
        pytest.skip("numba is not installed")
    monkeypatch.setattr(box_structure, "_HAVE_NUMBA", use_numba)

    # every corner of every cell, and points on the cell faces
    corners = np.indices((NCELLS_AXIS,) * 3).reshape(3, -1).T * CELL_SIZE
    on_faces = corners + np.array([0.0, 0.5, 0.25]) * CELL_SIZE
    points = np.concatenate([corners, on_faces])

    rng = np.random.default_rng(3)
    for _ in range(50):
        angles = rng.integers(-2, 3, 3) * 90
        reflections = rng.choice([-1, 1], 3)
        shift = rng.integers(-NCELLS_AXIS, NCELLS_AXIS, 3) * CELL_SIZE
        out = box_structure.rotate_coords_cartesian(
            points, angles, reflections=reflections, periodic_shift=shift, sidelengths=BOXSIZE, degrees=True
        )
        assert np.all((out >= 0) & (out <= BOXSIZE))
        # still on the cell faces, exactly, and no two points mapped to the same place within the periodic box
        np.testing.assert_array_equal(out / CELL_SIZE * 4, np.round(out / CELL_SIZE * 4))
        assert len(np.unique(np.mod(out, BOXSIZE), axis=0)) == len(points)
        # the inverse recovers the original points
        back = box_structure.rotate_coords_cartesian(
            out, angles, reflections=reflections, periodic_shift=shift, sidelengths=BOXSIZE, degrees=True, invert=True
        )
        np.testing.assert_allclose(np.mod(back, BOXSIZE), points, atol=1e-9)


# functions to test the consistency of the particles placed over many box tiles, snapshots and shells


def particle_rows(particles, velocities=False):
    """
    Rows of (snapshot, particle ID, position [Mpc]) of placed particles,
    sorted so two sets can be compared.

    If velocities is True, include velocities [km/s] in the same order.

    """
    snap_nr = particles["SnapshotNumber"].value.astype(int)
    ids = particles["ParticleIDs"].value.astype(int)
    coords = particles["Coordinates"].to_value("Mpc")
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0], ids, snap_nr))
    if velocities:
        return snap_nr[order], ids[order], coords[order], particles["Velocities"].to_value("km/s")[order]
    return snap_nr[order], ids[order], coords[order]


def assert_same_particles(rows, other_rows):
    """
    Two sets of placed particles are the same: same snapshots, IDs and positions.
    """
    assert len(rows[0]) == len(other_rows[0])
    np.testing.assert_array_equal(rows[0], other_rows[0])
    np.testing.assert_array_equal(rows[1], other_rows[1])
    np.testing.assert_allclose(rows[2], other_rows[2], atol=1e-6)


def place_particles(lightcone, redshift_range):
    """
    Place the dark matter particles of a fake simulation in a shell of the lightcone.
    """
    return lightcone.place_snapshot_particles_in_shell(
        redshift_range,
        property_names=["ParticleIDs", "Coordinates"],
        particle_types=PTYPE,
    )[PTYPE]


def place_lattice(lightcone, redshift_range, kind, run_dir):
    """
    Place the input lattice in a lightcone shell.
    Use kind to select between reading particles from the fake snapshots or haloes from
    the fake SOAP catalogue.

    Returns rows of (snapshot number, ID, position [Mpc] relative to the observer)
    """
    if kind == "particles":
        return particle_rows(place_particles(lightcone, redshift_range))

    halos = lightcone.place_halos_in_shell(redshift_range, halo_format=soap_format(run_dir, LATTICE_SIM))

    return particle_rows(
        {
            "SnapshotNumber": halos["Lightcone/SnapshotNumber"],
            "ParticleIDs": halos["InputHalos/HaloCatalogueIndex"],
            "Coordinates": halos["Lightcone/HaloCentre"],
        }
    )


def lattice_in_shell(r_min, r_max, beam_vector, ang_radius_deg):
    """
    Points [Mpc] of the lattice filling all space that the snapshot lattice makes when its box is tiled around the
    observer, (k + 1/2) * spacing - L/2 for every integer k along each axis, between r_min and r_max from the
    observer and in the beam.
    Finally, check no point are within 1e-3 Mpc of the edges of the shell or the beam.
    """
    k_max = int(np.ceil((r_max + 0.5 * BOXSIZE) / LATTICE_SPACING)) + 1
    axis = (np.arange(-k_max, k_max + 1) + 0.5) * LATTICE_SPACING - 0.5 * BOXSIZE
    axis = axis[np.abs(axis) <= r_max + LATTICE_SPACING]
    points = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), axis=-1).reshape(-1, 3)
    r = np.linalg.norm(points, axis=1)

    assert np.min(np.abs(r - r_min)) > 1e-3 and np.min(np.abs(r - r_max)) > 1e-3
    keep = (r >= r_min) & (r <= r_max)

    if beam_vector is not None:
        beam_vec = np.asarray(beam_vector, dtype=float) / np.linalg.norm(beam_vector)
        cos_angle = points[keep] @ beam_vec / r[keep]
        cos_edge = np.cos(np.deg2rad(ang_radius_deg))
        assert np.min(np.abs(cos_angle - cos_edge)) > 1e-9
        keep[keep] = cos_angle >= cos_edge
    return points[keep]


def lattice_index(coords):
    """
    Integer index (k_x, k_y, k_z) of points of the lattice of lattice_in_shell, checking they are on it.
    """
    k = np.rint((coords + 0.5 * BOXSIZE) / LATTICE_SPACING - 0.5).astype(int)
    np.testing.assert_allclose(coords, (k + 0.5) * LATTICE_SPACING - 0.5 * BOXSIZE, atol=1e-6)
    return k


@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
@pytest.mark.parametrize(
    "beam_vector, ang_radius_deg, r_range",
    [
        pytest.param(None, None, (440.0, 1110.0), id="all_sky"),
        pytest.param((0, 0, 1), 25.0, (110.0, 1610.0), id="beam_z_axis"),
        pytest.param((1, 2, 3), 25.0, (110.0, 1610.0), id="beam_off_axis"),
        pytest.param((1, 1, 1), 40.0, (110.0, 1610.0), id="beam_diagonal_wide"),
    ],
)
def test_lattice_over_many_tiles(
    fake_run_dir, fake_runs, beam_vector, ang_radius_deg, r_range, orientation_lock, figures_dir, request
):
    """
    Place particles from a uniform lattive across the whole snapshot box into a lightcone redshift shell with a radius
    larger than L/2. Therefore many tiles are needed within this shell.

    Test that the particles placed in the lightcone retain the same lattice structure:
        1) There are no gaps in the lattice
        2) The spaces between particles has not decreased or increased.

    """
    lightcone = new_lightcone(LATTICE_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg)
    snap_nr, ids, coords = place_lattice(lightcone, redshift_at_distance(r_range), "particles", fake_run_dir)

    expected = lattice_in_shell(*r_range, beam_vector, ang_radius_deg)

    placed_idx = lattice_index(coords)
    expected_idx = lattice_index(expected)
    unique_idx, counts = np.unique(placed_idx, axis=0, return_counts=True)
    assert np.all(counts == 1), f"{np.sum(counts > 1)} lattice points placed more than once"
    missing = len(expected_idx) - len(unique_idx)
    assert missing == 0, f"{missing} lattice points not placed"
    np.testing.assert_array_equal(unique_idx, np.unique(expected_idx, axis=0))

    # the shell needs many box tiles and several snapshots: the points come from more than one tile (tile n spans
    # [n L - L/2, n L + L/2) along each axis), and more than one snapshot fills the shell
    tiles = np.unique(np.floor(coords / BOXSIZE + 0.5).astype(int), axis=0)

    assert len(tiles) > 1, f"the points come from {len(tiles)} tile"
    assert len(np.unique(snap_nr)) > 1, f"the points come from {len(np.unique(snap_nr))} snapshot"

    z = redshift_at_distance(np.linalg.norm(coords, axis=1))
    for snap in np.unique(snap_nr):
        z_lo, z_hi = snapshot_redshifts.snapshot_redshift_range(OUTPUT_REDSHIFTS, snap)
        assert np.all((z[snap_nr == snap] >= z_lo - 1e-6) & (z[snap_nr == snap] <= z_hi + 1e-6))


@pytest.mark.parametrize("orientation_lock", [None, "sphere"])
@pytest.mark.parametrize(
    "beam_vector, ang_radius_deg, redshift_ranges",
    [
        pytest.param(None, None, (0.1, 0.163, 0.2), id="all_sky"),
        pytest.param((1, 2, 3), 20.0, (0.05, 0.137, 0.3), id="beam_off_axis"),
    ],
)
def test_consecutive_shells(fake_runs, beam_vector, ang_radius_deg, redshift_ranges, orientation_lock):
    """
    Test that placing two consecutive shells ([z0, z1] and [z1, z2]), gives exactly the particles of expected from a
    larger shell [z0, z2].

    At the shared boundary check for:

    1. missing particles
    2. duplicated particles

    """
    z0, z1, z2 = redshift_ranges
    lightcone = new_lightcone(HALO_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg)
    inner = particle_rows(place_particles(lightcone, (z0, z1)))
    outer = particle_rows(place_particles(lightcone, (z1, z2)))
    whole = particle_rows(place_particles(lightcone, (z0, z2)))

    assert len(inner[0]) > 0 and len(outer[0]) > 0
    combined = tuple(np.concatenate([a, b]) for a, b in zip(inner, outer))
    order = np.lexsort((combined[2][:, 2], combined[2][:, 1], combined[2][:, 0], combined[1], combined[0]))
    assert_same_particles(tuple(a[order] for a in combined), whole)


@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
@pytest.mark.parametrize("beam_vector", [(0, 0, 1), (1, 2, 3), (-1, 0.5, 0.2), (0.1, 0.5, -0.9)])
def test_beam_is_part_of_all_sky(fake_runs, beam_vector, orientation_lock):
    """
    Test that for all orientation locks a beam is exactly the part of the all-sky lightcone inside its cone.

    The overlapping footprints of the BEAM and ALLSKY methods should return the same particles from the same snapshots
    at the same positions.
    """
    redshift_range, ang_radius_deg = (0.1, 0.2), 20.0
    all_sky = particle_rows(place_particles(new_lightcone(HALO_SIM, None, orientation_lock), redshift_range))
    beam = particle_rows(
        place_particles(
            new_lightcone(HALO_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg), redshift_range
        )
    )

    beam_vec = np.asarray(beam_vector, dtype=float) / np.linalg.norm(beam_vector)
    cos_angle = all_sky[2] @ beam_vec / np.linalg.norm(all_sky[2], axis=1)
    in_cone = cos_angle >= np.cos(np.deg2rad(ang_radius_deg))
    assert len(beam[0]) > 0
    assert_same_particles(tuple(a[in_cone] for a in all_sky), beam)


# test velocities are correctly updated.
@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
@pytest.mark.parametrize(
    "beam_vector, ang_radius_deg", [(None, None), ((1, 2, 3), 20.0)], ids=["all_sky", "beam_off_axis"]
)
def test_velocities_reoriented_with_the_coordinates(fake_runs, beam_vector, ang_radius_deg, orientation_lock):
    """
    Test that velocities are turned and reflected the same as the coordinates, but without the shift or the tile's
    offset. In the lattice each particle's velocity [km/s] is the vector [Mpc] from its cell's centre to it, and cells
    move whole, so after placement it must still be the vector from the centre of the particle's cell in the lightcone
    to the particle, in every tile of a shell crossing many tiles.
    Check the velocities change but nothing else, and without them none are returned.
    """
    redshift_range = (0.05, 0.3)
    lightcone = new_lightcone(
        LATTICE_SIM, beam_vector, orientation_lock, orientation_seed=3, ang_radius_deg=ang_radius_deg
    )

    particles = lightcone.place_snapshot_particles_in_shell(
        redshift_range,
        property_names=["ParticleIDs", "Coordinates", "Velocities"],
        particle_types=PTYPE,
    )[PTYPE]

    coords = particles["Coordinates"].to_value("Mpc")
    velocities = particles["Velocities"].to_value("km/s")
    assert len(coords) > 10000

    tiles = np.floor(coords / BOXSIZE + 0.5).astype(int)
    assert len(np.unique(tiles, axis=0)) > 5

    # the cells of the lightcone: tile (0, 0, 0) is the box centred on the observer
    cell_centres = (np.floor((coords + 0.5 * BOXSIZE) / CELL_SIZE) + 0.5) * CELL_SIZE - 0.5 * BOXSIZE
    np.testing.assert_allclose(velocities, coords - cell_centres, atol=1e-6)

    # the particles are re-oriented, not just carried through: some velocities differ from the snapshot's
    lattice = lattice_positions()
    ids = particles["ParticleIDs"].value.astype(int)
    snapshot_velocities = lattice[ids] - (np.floor(lattice[ids] / CELL_SIZE) + 0.5) * CELL_SIZE
    assert not np.allclose(velocities, snapshot_velocities, atol=1e-6)

    np.testing.assert_allclose(
        np.linalg.norm(velocities, axis=1), np.linalg.norm(snapshot_velocities, axis=1), atol=1e-6
    )

    # the same particles without the velocities, and none returned
    without = new_lightcone(
        LATTICE_SIM, beam_vector, orientation_lock, orientation_seed=3, ang_radius_deg=ang_radius_deg
    )

    placed = place_particles(without, redshift_range)

    assert "Velocities" not in placed or placed["Velocities"] is None

    assert_same_particles(particle_rows(placed), particle_rows(particles))


# the lattice without re-orientation, check that every tile is the same as the snapshot box


def unchanged_orientation_table(directory):
    """
    Write an orientation table of one row that leaves every box tile unchanged: no rotation, reflection or cell shift.

    Returns the path of the table file.
    """
    orientation = pytest.importorskip(snapshot_lightcone.__name__.rsplit(".", 1)[0] + ".snapshot_orientation")
    filename = Path(directory) / "unchanged_orientation_table.yaml"
    orientation.write_orientation_tables(
        filename, tables={"QuarterTurns": [[0, 0, 0]], "Reflections": [[1, 1, 1]], "CellShifts": [[0, 0, 0]]}
    )
    return filename


def not_reoriented_wrong_ids(ids, coords):
    """
    For a lightcone that is not re-oriented, the number of points whose ID is not the same as lattice point of
    the initial snapshot box they were copied from: the point wrapped back into the box, (position + L/2) modulo L.
    The observer is always at the centre of the box.

    Return wrapped ids
    """

    wrapped = np.mod(coords + 0.5 * BOXSIZE, BOXSIZE)  # wrap coords

    return int(np.sum(np.any(np.abs(wrapped - lattice_positions()[ids]) > 1e-6, axis=1)))


@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
@pytest.mark.parametrize(
    "beam_vector, ang_radius_deg, r_range",
    [
        pytest.param(None, None, (440.0, 1110.0), id="all_sky"),
        pytest.param((0, 0, 1), 25.0, (110.0, 1610.0), id="beam_z_axis"),
        pytest.param((1, 2, 3), 25.0, (110.0, 1610.0), id="beam_off_axis"),
    ],
)
def test_not_reoriented_lattice_carries_the_ids_of_the_box(
    fake_run_dir, fake_runs, tmp_path, beam_vector, ang_radius_deg, r_range, orientation_lock
):
    """
    With an orientation table of one unchanged row, the lightcone is made of only exact periodic replicas of the
    snapshot box.

    Test that every point in the lattice is placed into the lightcone exactly once, and carries the ID of its periodic
    copy of the snapshot box, so each is repeated exactly as often as its periodic copies fall in the shell.

    Iterate thought locks to test that they do not change the resulting non-rotation lattice but that different locks
    still change how the tiles are found and split (a "sphere" tile is used once for each layer it crosses).
    In this test haloes are placed exactly where the particles are.
    """

    table = unchanged_orientation_table(tmp_path)
    expected_idx = np.unique(lattice_index(lattice_in_shell(*r_range, beam_vector, ang_radius_deg)), axis=0)
    placed = {}
    for kind in ("particles", "halos"):
        lightcone = new_lightcone(
            LATTICE_SIM, beam_vector, orientation_lock, orientation_table=table, ang_radius_deg=ang_radius_deg
        )
        snap_nr, ids, coords = place_lattice(lightcone, redshift_at_distance(r_range), kind, fake_run_dir)
        unique_idx, counts = np.unique(lattice_index(coords), axis=0, return_counts=True)
        assert np.all(counts == 1), f"{kind}: {np.sum(counts > 1)} lattice points placed more than once"
        np.testing.assert_array_equal(unique_idx, expected_idx)
        assert not_reoriented_wrong_ids(ids, coords) == 0, f"{kind}: points with the ID of another point of the box"
        assert len(np.unique(np.floor(coords / BOXSIZE + 0.5).astype(int), axis=0)) > 1
        placed[kind] = (snap_nr, ids, coords)
    # the same points as particles and as haloes, compared in the same order
    particles, halos = placed["particles"], placed["halos"]
    order_p = np.lexsort((particles[1], particles[0]))
    order_h = np.lexsort((halos[1], halos[0]))
    np.testing.assert_array_equal(particles[0][order_p], halos[0][order_h])
    np.testing.assert_array_equal(particles[1][order_p], halos[1][order_h])
    np.testing.assert_allclose(particles[2][order_p], halos[2][order_h], atol=1e-6)


def test_not_reoriented_check_finds_wrong_ids():
    """
    Test that not_reoriented_wrong_ids passes correct placements of points in a lattice, in any tile, and finds
    swapped IDs.
    """
    ids = np.arange(len(lattice_positions()))
    coords = lattice_positions() - 0.5 * BOXSIZE
    assert not_reoriented_wrong_ids(ids, coords) == 0
    assert not_reoriented_wrong_ids(ids, coords + [BOXSIZE, 0.0, -2 * BOXSIZE]) == 0
    swapped = ids.copy()
    swapped[[3, 40]] = swapped[[40, 3]]
    assert not_reoriented_wrong_ids(swapped, coords) == 2


@pytest.mark.parametrize("orientation_lock", [None, "sphere"])
@pytest.mark.parametrize("beam_vector, ang_radius_deg, redshift_range", LIGHTCONES)
def test_file_by_file_placement(fake_runs, beam_vector, ang_radius_deg, redshift_range, orientation_lock):
    """
    Test that placing the particles one file at a time gives exactly the particles of reading and
    placing all files are once.
    """
    lightcone = new_lightcone(HALO_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg)
    whole = particle_rows(place_particles(lightcone, redshift_range))

    numb_files, files = lightcone.gather_files(PTYPE, redshift_range)
    assert numb_files > 0
    per_file = []
    for file_number in range(numb_files):
        particles = lightcone.place_file_in_shell(file_number, PTYPE, ["ParticleIDs", "Coordinates"])
        if particles:
            particles["SnapshotNumber"] = unyt.unyt_array(
                np.full(len(particles["ParticleIDs"]), files[file_number].snap_nr), "dimensionless"
            )
            per_file.append({name: particles[name].copy() for name in ("SnapshotNumber", "ParticleIDs", "Coordinates")})
    combined = {name: np.concatenate([d[name] for d in per_file]) for name in per_file[0]}
    assert_same_particles(particle_rows(combined), whole)


def mpiexec_command():
    """
    mpiexec of the MPI library mpi4py uses, next to the Python executable if it is there (e.g. the mpich wheel),
    otherwise on the PATH. None if there is none.
    """
    local = Path(sys.executable).parent / "mpiexec"
    return str(local) if local.is_file() else shutil.which("mpiexec")


# each case on one number of ranks (2, 3 or 4 between them)
@pytest.mark.parametrize(
    "nr_ranks, sim_name, beam_vector, ang_radius_deg, redshift_range, orientation_lock, redistribute, "
    "max_particles_per_read",
    [
        pytest.param(2, HALO_SIM, None, None, (0.1, 0.2), None, False, None, id="all_sky-2"),
        pytest.param(3, HALO_SIM, None, None, (0.1, 0.2), "sphere", False, None, id="all_sky_sphere-3"),
        pytest.param(4, HALO_SIM, None, None, (0.1, 0.2), "cube", False, 150, id="all_sky_batches-4"),
        pytest.param(3, HALO_SIM, (1, 2, 3), 20.0, (0.05, 0.3), "cube", False, None, id="beam-3"),
        pytest.param(2, HALO_SIM, (1, 2, 3), 20.0, (0.05, 0.3), None, True, None, id="beam_redistributed-2"),
        pytest.param(3, LATTICE_SIM, (0, 0, 1), 25.0, (0.05, 0.3), None, False, None, id="lattice_beam-3"),
        # one snapshot and at most two files, so some ranks are given no files to read
        pytest.param(
            4, HALO_SIM, (0, 0, 1), 20.0, (0.06, 0.07), None, True, None, id="beam_redistributed_ranks_without_files-4"
        ),
    ],
)
def test_mpi_matches_serial(
    fake_run_dir,
    tmp_path,
    nr_ranks,
    sim_name,
    beam_vector,
    ang_radius_deg,
    redshift_range,
    orientation_lock,
    redistribute,
    max_particles_per_read,
):
    """
    Test that the mpi and serial methods achieve the same results.
    """
    pytest.importorskip("mpi4py")
    mpiexec = mpiexec_command()
    if mpiexec is None:
        pytest.skip("mpiexec is not available")

    args = dict(
        run_dir=str(fake_run_dir),
        sim_name=sim_name,
        beam_vector=beam_vector,
        ang_radius_deg=ang_radius_deg,
        redshift_range=redshift_range,
        orientation_lock=orientation_lock,
        redistribute=redistribute,
        max_particles_per_read=max_particles_per_read,
        output=str(tmp_path / "placed"),
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
    run = subprocess.run(
        [
            mpiexec,
            "-n",
            str(nr_ranks),
            sys.executable,
            str(Path(__file__).parent / "mpi_place_particles.py"),
            json.dumps(args),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]

    ranks = [np.load(tmp_path / f"placed.{rank}.npz") for rank in range(nr_ranks)]

    for rank in ranks:
        assert len(rank["snap_nr"]) == len(rank["ids"]) == len(rank["coords"])

    assert sum(len(rank["ids"]) > 0 for rank in ranks) > 1, "the particles were not split between the ranks"

    snap_nr, ids, coords, velocities = (
        np.concatenate([rank[name] for rank in ranks]) for name in ("snap_nr", "ids", "coords", "velocities")
    )
    order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0], ids, snap_nr))
    parallel = snap_nr[order], ids[order], coords[order]

    lightcone = new_lightcone(sim_name, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg)

    serial = particle_rows(
        lightcone.place_snapshot_particles_in_shell(
            redshift_range,
            property_names=["ParticleIDs", "Coordinates", "Velocities"],
            particle_types=PTYPE,
        )[PTYPE],
        velocities=True,
    )
    assert_same_particles(parallel, serial[:3])

    np.testing.assert_allclose(velocities[order], serial[3], atol=1e-6)


# each case on one number of ranks (2 or 3 between them): an mpiexec run costs seconds to start
@pytest.mark.parametrize(
    "nr_ranks, beam_vector, ang_radius_deg, redshift_range, orientation_lock, soap_chunk_size, redistribute",
    [
        pytest.param(2, None, None, (0.1, 0.2), None, None, False, id="all_sky-2"),
        pytest.param(3, None, None, (0.1, 0.2), "sphere", 700, False, id="all_sky_sphere_chunks-3"),
        pytest.param(2, (1, 2, 3), 20.0, (0.05, 0.3), "cube", None, False, id="beam-2"),
        pytest.param(3, (1, 2, 3), 20.0, (0.05, 0.3), None, 1000, True, id="beam_chunks_redistributed-3"),
        # one snapshot in one piece, so some ranks are given nothing to read
        pytest.param(
            3, (0, 0, 1), 20.0, (0.06, 0.07), None, 10 * NHALOS, True, id="beam_redistributed_ranks_without_pieces-3"
        ),
    ],
)
def test_mpi_halos_match_serial(
    fake_run_dir,
    tmp_path,
    nr_ranks,
    beam_vector,
    ang_radius_deg,
    redshift_range,
    orientation_lock,
    soap_chunk_size,
    redistribute,
):
    """
    Same as above, but for haloes.
    Haloes placed with the SOAP catalogues shared between MPI ranks are the haloes placed in serial.
    """
    pytest.importorskip("mpi4py")
    mpiexec = mpiexec_command()
    if mpiexec is None:
        pytest.skip("mpiexec is not available")

    args = dict(
        run_dir=str(fake_run_dir),
        beam_vector=beam_vector,
        ang_radius_deg=ang_radius_deg,
        redshift_range=redshift_range,
        orientation_lock=orientation_lock,
        soap_chunk_size=soap_chunk_size,
        redistribute=redistribute,
        output=str(tmp_path / "placed"),
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
    run = subprocess.run(
        [
            mpiexec,
            "-n",
            str(nr_ranks),
            sys.executable,
            str(Path(__file__).parent / "mpi_place_halos.py"),
            json.dumps(args),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]

    names = ("snap_nr", "index", "soap_index", "centre", "a")
    ranks = [np.load(tmp_path / f"placed.{rank}.npz") for rank in range(nr_ranks)]
    expect_split = redistribute or soap_chunk_size != 10 * NHALOS

    if expect_split:
        assert sum(len(rank["index"]) > 0 for rank in ranks) > 1, "the haloes were not split between the ranks"

    if redistribute:
        counts = [len(rank["index"]) for rank in ranks]
        assert max(counts) - min(counts) <= 1

    parallel = {name: np.concatenate([rank[name] for rank in ranks]) for name in names}

    lightcone = new_lightcone(HALO_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg)
    halos = lightcone.place_halos_in_shell(redshift_range, halo_format=soap_format(fake_run_dir))

    serial = {
        "snap_nr": halos["Lightcone/SnapshotNumber"].value.astype(int),
        "index": halos["InputHalos/HaloCatalogueIndex"].value.astype(int),
        "soap_index": halos["InputHalos/SOAPIndex"].value.astype(int),
        "centre": halos["Lightcone/HaloCentre"].to_value("Mpc"),
        "a": halos["Lightcone/ExpansionFactor"].value,
    }

    assert len(serial["index"]) > 0

    def in_order(rows):
        order = np.lexsort(
            (rows["centre"][:, 2], rows["centre"][:, 1], rows["centre"][:, 0], rows["index"], rows["snap_nr"])
        )
        return {name: values[order] for name, values in rows.items()}

    parallel, serial = in_order(parallel), in_order(serial)
    for name in names:
        np.testing.assert_array_equal(parallel[name], serial[name], err_msg=name)


@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
@pytest.mark.parametrize("sim_name", [HALO_SIM, LATTICE_SIM])
def test_all_sky_within_half_a_box_length_is_the_snapshot(fake_runs, sim_name, orientation_lock):
    """
    Test that for when the tile is not rotated, reflected or has a periodic shift the particles are in the
    same position about the observer as in the snapshot.

    An all-sky lightcone with radius L/2 is filled only by tile, (0, 0, 0).
    The tile is not rotated, reflected or shifted (with or without a lock), so every snapshot particle
    within half a box length of the centre is placed exactly once, at its snapshot position less half a box length,
    from the snapshot whose redshift range holds its distance from the observer.
    """
    lightcone = new_lightcone(sim_name, None, orientation_lock)
    observer_tile = (
        (0, 0, 0, 0) if orientation_lock == "sphere" else (0, 0, 0)
    )  # "sphere" labels tiles with their layer
    rot_angles, reflections, shift = lightcone._snapshot_reorientation(observer_tile)
    assert np.all(rot_angles == 0) and np.all(reflections == 1) and np.all(shift == 0)

    r_max = 0.5 * BOXSIZE
    redshift_range = (0.0, float(redshift_at_distance(r_max)))
    placed = particle_rows(place_particles(lightcone, redshift_range))

    # every particle of each snapshot, at its box position less half a box length, in the part of the shell
    # the snapshot fills
    snap_length_in_mpc = (MPC_CM * unyt.cm).to_value("Mpc")
    expected = [], [], []
    near_boundary = 0
    for snap_nr in SNAPSHOTS:
        z_lo, z_hi = snapshot_redshifts.snapshot_redshift_range(OUTPUT_REDSHIFTS, snap_nr)
        r_lo, r_hi = Cosmology.COSMO.comoving_distance([max(z_lo, 0.0), min(z_hi, redshift_range[1])]).to_value("Mpc")
        if z_lo >= redshift_range[1]:
            continue
        if sim_name == HALO_SIM:
            # updated to match new halo ids without offset.
            ids, pos = (
                np.arange(NHALOS),
                halo_positions(np.random.default_rng(snap_nr)),
            )
        else:
            pos = lattice_positions()
            ids = np.arange(len(pos))

        # in Mpc, converted from the snapshot length unit as the placed coordinates are
        lightcone_pos = (pos - 0.5 * BOXSIZE) * snap_length_in_mpc
        r = np.linalg.norm(lightcone_pos, axis=1)

        # leave out the particles within 1e-6 Mpc of the edges of the shell or a snapshot's range
        edge = (np.abs(r - r_lo) < 1e-6) | (np.abs(r - r_hi) < 1e-6)
        near_boundary += np.count_nonzero(edge & (r >= r_lo - 1e-6) & (r <= r_hi + 1e-6))
        keep = (r >= r_lo) & (r <= r_hi) & ~edge
        expected[0].append(np.full(np.count_nonzero(keep), snap_nr))
        expected[1].append(ids[keep])
        expected[2].append(lightcone_pos[keep])

    expected = tuple(np.concatenate(a) for a in expected)
    order = np.lexsort((expected[2][:, 2], expected[2][:, 1], expected[2][:, 0], expected[1], expected[0]))
    expected = tuple(a[order] for a in expected)

    # leave out the same particles from those placed
    r_placed = np.linalg.norm(placed[2], axis=1)
    snapshot_edges = Cosmology.COSMO.comoving_distance(
        [z for snap_nr in SNAPSHOTS for z in snapshot_redshifts.snapshot_redshift_range(OUTPUT_REDSHIFTS, snap_nr)]
        + [redshift_range[1]]
    ).to_value("Mpc")
    on_edge = np.any(np.abs(r_placed[:, None] - snapshot_edges[None, :]) < 1e-6, axis=1)
    placed = tuple(a[~on_edge] for a in placed)

    assert near_boundary <= 10
    assert len(placed[0]) > 0

    assert_same_particles(placed, expected)

    np.testing.assert_allclose(placed[2], expected[2], rtol=0, atol=1e-9)  # the same positions, to float rounding


@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
@pytest.mark.parametrize(
    "beam_vector, ang_radius_deg, redshift_range",
    [
        pytest.param(None, None, (0.1, 0.27), id="all_sky"),
        pytest.param((1, 2, 3), 20.0, (0.05, 0.4), id="beam_off_axis"),
        pytest.param((0, 0, 1), 40.0, (0.05, 0.4), id="beam_z_axis_wide"),
    ],
)
def test_number_density(fake_runs, beam_vector, ang_radius_deg, redshift_range, orientation_lock):
    """
    Test that the number of particles placed matches the number density of the snapshots times the volume they fill,
    within 3 sigma.
    Repeat for the whole redshift shell, the shell filled by each individual snapshot and for each octant on the sky.
    Excludes particles/ haloes on snapshot box faces.
    """
    lightcone = new_lightcone(HALO_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg)
    snap_nr, ids, coords = particle_rows(place_particles(lightcone, redshift_range))

    uniform = ids >= NEDGE  # updated to match 0 offset snapshot IDs
    snap_nr, coords = snap_nr[uniform], coords[uniform]

    density = (NHALOS - NEDGE) / BOXSIZE**3  # [Mpc^-3]
    solid_angle = 4 * np.pi if beam_vector is None else 2 * np.pi * (1 - np.cos(np.deg2rad(ang_radius_deg)))

    def expected_count(z_lo, z_hi, fraction_of_sky=1.0):
        r_lo, r_hi = Cosmology.COSMO.comoving_distance([z_lo, z_hi]).to_value("Mpc")
        return density * fraction_of_sky * solid_angle / 3 * (r_hi**3 - r_lo**3)

    def assert_poisson(count, expected, what):
        fail_str = (
            f"{what}: {count} particles, {expected:.0f} expected ({(count - expected) / np.sqrt(expected):+.1f} sigma)"
        )
        assert abs(count - expected) < 3 * np.sqrt(expected), fail_str

    # whole shell
    assert_poisson(len(snap_nr), expected_count(*redshift_range), "whole shell")

    # the part of the shell each snapshot fills
    snapshots_used = 0
    for snap in SNAPSHOTS:
        z_lo, z_hi = snapshot_redshifts.snapshot_redshift_range(OUTPUT_REDSHIFTS, snap)
        z_lo, z_hi = max(z_lo, redshift_range[0]), min(z_hi, redshift_range[1])
        if z_lo >= z_hi:
            assert np.count_nonzero(snap_nr == snap) == 0
            continue
        snapshots_used += 1
        assert_poisson(np.count_nonzero(snap_nr == snap), expected_count(z_lo, z_hi), f"snapshot {snap}")
    assert snapshots_used > 1

    # each octant of the sky
    if beam_vector is None:
        octant = (coords[:, 0] > 0) * 4 + (coords[:, 1] > 0) * 2 + (coords[:, 2] > 0)
        for i in range(8):
            assert_poisson(
                np.count_nonzero(octant == i), expected_count(*redshift_range, fraction_of_sky=1 / 8), f"octant {i}"
            )


# objects repeated over the box tiles


def placed_particles_by_tile(lightcone, redshift_range, ang_radius_deg):
    """
    Place dark matter particles in a shell one file at a time and label each particle with the tile it was placed from.

    Returns arrays of the snapshot number, particle ID and tile label of each particle placed.

    """
    numb_files, files = lightcone.gather_files(PTYPE, redshift_range)
    snap_nr, ids, tiles = [], [], []

    for file_number in range(numb_files):
        # each file is placed in every tile that uses it, each particle labelled with its tile (TileIndex)
        particles = lightcone.place_file_in_shell(file_number, PTYPE, ["ParticleIDs", "Coordinates", "TileIndex"])

        if not particles:
            continue

        n = len(particles["ParticleIDs"])

        # store additional properties
        snap_nr.append(np.full(n, files[file_number].snap_nr))
        ids.append(particles["ParticleIDs"].value.astype(int))
        tiles.append(particles["TileIndex"].value.astype(int))

    return np.concatenate(snap_nr), np.concatenate(ids), np.concatenate(tiles)


def placed_halos_by_tile(lightcone, halo_format, redshift_range, ang_radius_deg, monkeypatch):
    """
    Same as above but for haloes.

    Place the haloes of the SOAP catalogues in a shell and label each halo with the tile it was placed from.
    Use place_halos_in_shell to move haloes into one tile at a time then keep those in the shell,
    so the tile of each halo kept is the one of the last call to _to_lightcone.

    Returns arrays of the snapshot number, halo ID (SOAP catalogue index) and tile label of each halo placed.

    """
    current = {}
    kept_tiles = []
    to_lightcone = lightcone._to_lightcone  # moves the haloes of a catalogue into one tile
    select_in_shell = lightcone._SnapshotLightcone__select_particles_in_shell

    def to_lightcone_and_record_tile(coords, tile, cell_data):
        current["tile"] = tile
        return to_lightcone(coords, tile, cell_data)

    def select_and_record_tile(*args, **kwargs):
        keep_idx, other = select_in_shell(*args, **kwargs)
        kept_tiles.extend([current["tile"]] * len(keep_idx))
        return keep_idx, other

    monkeypatch.setattr(lightcone, "_to_lightcone", to_lightcone_and_record_tile)
    monkeypatch.setattr(lightcone, "_SnapshotLightcone__select_particles_in_shell", select_and_record_tile)

    halos = lightcone.place_halos_in_shell(redshift_range, halo_format=halo_format)
    monkeypatch.undo()

    snap_nr = halos["Lightcone/SnapshotNumber"].value.astype(int)
    assert len(kept_tiles) == len(snap_nr), "could not match every halo placed to a tile"
    return (
        snap_nr,
        halos["InputHalos/HaloCatalogueIndex"].value.astype(int),
        np.array(kept_tiles, dtype=int).reshape(-1, 3),
    )


def assert_unique_ids_in_fake_run(run_dir):
    """
    A repeated ID in the lightcone can only be the same object placed again.
    Every particle of the fake simulation data has its own ParticleID, and every halo of a SOAP catalogue
    has its own HaloCatalogueIndex and snapshot number.
    """
    halo_dir = run_dir / BOX_RES / HALO_SIM
    halo_ids_of_snapshot = []
    for snap_nr in SNAPSHOTS:
        snapshot_files = sorted((halo_dir / "snapshots" / f"flamingo_{snap_nr:04d}").glob("*.hdf5"))
        particle_ids = []
        for name in snapshot_files:
            with h5py.File(name, "r") as f:
                particle_ids.append(f[f"{PTYPE}/ParticleIDs"][...])
        particle_ids = np.concatenate(particle_ids)
        with h5py.File(halo_dir / "SOAP" / f"halo_properties_{snap_nr:04d}.hdf5", "r") as f:
            halo_ids = f["InputHalos/HaloCatalogueIndex"][...]
        assert len(np.unique(particle_ids)) == len(particle_ids) == NHALOS
        assert len(np.unique(halo_ids)) == len(halo_ids) == NHALOS
        halo_ids_of_snapshot.append(np.sort(halo_ids))
    # the same IDs in every snapshot
    assert all(np.array_equal(ids, halo_ids_of_snapshot[0]) for ids in halo_ids_of_snapshot)


def assert_no_repeats_in_a_tile(snap_nr, ids, tiles, what):
    """
    Test that a particle is not repeated more than the number of tiles within the lightcone.
    Each tile holds one copy of the snapshot box, so an object (snapshot, ID) is placed at most once in a tile. Across
    the lightcone it is placed at most once per tile its snapshot fills, so never more often than the number of
    those tiles.

    Returns the most times any one object was placed.
    """
    rows = np.column_stack([snap_nr, ids, tiles])
    unique_rows, counts = np.unique(rows, axis=0, return_counts=True)
    repeated = unique_rows[counts > 1]
    fail_str = (
        f"{len(repeated)} {what} placed more than once in a tile, e.g. (snapshot, ID, tile) = {repeated[:3].tolist()}"
    )
    assert len(repeated) == 0, fail_str

    objects, placements = np.unique(np.column_stack([snap_nr, ids]), axis=0, return_counts=True)
    for snap in np.unique(snap_nr):
        n_tiles = len(np.unique(tiles[snap_nr == snap], axis=0))
        most = placements[objects[:, 0] == snap].max()
        fail_str = f"a {what[:-1]} of snapshot {snap} placed {most} times, its snapshot fills {n_tiles} tiles"
        assert most <= n_tiles, fail_str
    assert np.all(placements <= len(np.unique(tiles, axis=0)))
    return placements.max()


# example params for duplication tests.
@pytest.mark.parametrize("orientation_lock", [None, "cube"])
@pytest.mark.parametrize(
    "beam_vector, ang_radius_deg, redshift_range",
    [
        pytest.param(None, None, (0.1, 0.27), id="all_sky"),
        pytest.param((1, 2, 3), 20.0, (0.05, 0.4), id="beam_off_axis"),
        pytest.param((0, 0, 1), 40.0, (0.05, 0.4), id="beam_z_axis_wide"),
    ],
)
def test_no_repeats_within_a_tile(
    fake_run_dir, fake_runs, beam_vector, ang_radius_deg, redshift_range, orientation_lock, monkeypatch
):
    """
    Test the number of times a halo and particle are placed in the same tiles.
    Excluding orientation_lock=='sphere', each tile is one re-oriented copy of the snapshot box, so no particle
    or halo should be placed twice in the same tile. For the whole lightcone each particle or halo is can only placed
    as many times as there are new tiles filled by the corresponding snapshot box.
    """
    assert_unique_ids_in_fake_run(fake_run_dir)

    lightcone = new_lightcone(HALO_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg)
    particles = placed_particles_by_tile(lightcone, redshift_range, ang_radius_deg)
    halos = placed_halos_by_tile(lightcone, fake_runs, redshift_range, ang_radius_deg, monkeypatch)

    assert len(particles[0]) > 0 and len(halos[0]) > 0

    most_particle = assert_no_repeats_in_a_tile(*particles, "particles")
    most_halo = assert_no_repeats_in_a_tile(*halos, "halos")
    if beam_vector is None:
        # the shell reaches past the observer's box, so objects are placed in more than one tile
        assert most_particle > 1 and most_halo > 1

    # the same objects in the same tiles
    def sorted_rows_by_tile(snap_nr, ids, tiles):
        rows = np.column_stack([snap_nr, ids, tiles])
        return rows[np.lexsort(rows.T[::-1])]

    np.testing.assert_array_equal(sorted_rows_by_tile(*halos), sorted_rows_by_tile(*particles))


def read_fake_snapshot(sim_name, snap_nr):
    """
    The particle IDs and positions [Mpc] of a snapshot of a fake simulation, read straight from its files.
    """
    snap_dir = Path(os.environ["SWIFTLET_FLAMINGO_DIR"]) / BOX_RES / sim_name / "snapshots" / f"flamingo_{snap_nr:04d}"
    ids, pos = [], []
    for filename in sorted(snap_dir.glob("*.hdf5")):
        with h5py.File(filename, "r") as f:
            ids.append(f[f"{PTYPE}/ParticleIDs"][...])
            pos.append(f[f"{PTYPE}/Coordinates"][...])
    return np.concatenate(ids).astype(int), np.concatenate(pos)


def expected_placements_by_tile(lightcone, sim_name, beam_vector, ang_radius_deg, margin=1e-3):
    """
    The placements expected from the (snapshot, tile) pieces of the last shell placed: every object of the snapshot
    is moved into the tile and kept if it is in that tile's part of the shell (and the beam), independently of the
    cells the lightcone selects to read.

    Returns (snapshot numbers, IDs, tiles) of the objects expected, and the set of (snapshot, ID) within margin [Mpc]
    of a shell or beam edge, whose placement depends on rounding.
    """
    beam_vec = None if beam_vector is None else np.asarray(beam_vector, dtype=float) / np.linalg.norm(beam_vector)
    snap_nr, ids, tiles, ambiguous = [], [], [], set()

    for record in lightcone.last_shell.pieces:
        box_ids, box_pos = read_fake_snapshot(sim_name, record.snap_nr)
        coords = lightcone.snapshot_to_lightcone(record.snap_nr, box_pos, tile=record.tile)
        r = np.linalg.norm(coords, axis=1)
        r_in, r_out = Cosmology.COSMO.comoving_distance(list(record.z_range)).to_value("Mpc")

        # distance to the nearest edge of the tile's part of the shell, and of the beam
        edge_distance = np.minimum(np.abs(r - r_in), np.abs(r - r_out))
        keep = (r >= r_in) & (r <= r_out)

        if beam_vec is not None:
            angle = np.arccos(np.clip(coords @ beam_vec / np.maximum(r, 1e-300), -1.0, 1.0))
            ang_radius = np.deg2rad(ang_radius_deg)
            keep &= angle <= ang_radius
            edge_distance = np.minimum(edge_distance, r * np.abs(angle - ang_radius))

        for i in np.flatnonzero(edge_distance < margin):
            ambiguous.add((int(record.snap_nr), int(box_ids[i])))

        n = int(np.sum(keep))

        snap_nr.append(np.full(n, record.snap_nr))
        ids.append(box_ids[keep])
        tiles.append(np.tile(np.asarray(record.tile, dtype=int), (n, 1)))

    return np.concatenate(snap_nr), np.concatenate(ids), np.concatenate(tiles), ambiguous


@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
@pytest.mark.parametrize(
    "beam_vector, ang_radius_deg, redshift_range",
    [
        pytest.param(None, None, (0.1, 0.27), id="all_sky"),
        pytest.param((1, 2, 3), 20.0, (0.05, 0.4), id="beam_off_axis"),
        pytest.param((0, 0, 1), 40.0, (0.05, 0.4), id="beam_z_axis_wide"),
    ],
)
def test_exact_number_of_repeats(fake_runs, beam_vector, ang_radius_deg, redshift_range, orientation_lock):
    """
    Test that each particle is placed exactly once in every tile its snapshot fills where its copy lies in that
    tile's part of the shell (and the beam), and in no other tile. This includes a snapshot filling
    several tiles of the same layer.
    """
    lightcone = new_lightcone(HALO_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg)

    placed = placed_particles_by_tile(lightcone, redshift_range, ang_radius_deg)
    expected_snap, expected_ids, expected_tiles, ambiguous = expected_placements_by_tile(
        lightcone, HALO_SIM, beam_vector, ang_radius_deg
    )

    # some haloes of the fake simulation sit on cell faces on purpose, so a few land exactly on an edge
    assert len(ambiguous) < 0.02 * len(expected_ids), "too many objects on the edges of the shell to compare"

    def rows_without_ambiguous(snap_nr, ids, tiles):
        clear = np.array([(int(s), int(i)) not in ambiguous for s, i in zip(snap_nr, ids)], dtype=bool)
        rows = np.column_stack([snap_nr, ids, tiles])[clear]
        return rows[np.lexsort(rows.T[::-1])]

    placed_rows = rows_without_ambiguous(*placed)
    expected_rows = rows_without_ambiguous(expected_snap, expected_ids, expected_tiles)

    # the same tiles for every object, so the same number of repeats
    np.testing.assert_array_equal(placed_rows, expected_rows)
    _, placed_counts = np.unique(placed_rows[:, :2], axis=0, return_counts=True)
    _, expected_counts = np.unique(expected_rows[:, :2], axis=0, return_counts=True)
    np.testing.assert_array_equal(placed_counts, expected_counts)

    if beam_vector is None:
        # the all-sky shell has snapshots filling several tiles of one layer, with objects repeated across them
        layer = np.array([lightcone._orientation_layer(tuple(tile)) for tile in placed_rows[:, 2:]])
        rows_with_layer = np.column_stack([placed_rows[:, :2], layer])
        _, per_layer = np.unique(rows_with_layer, axis=0, return_counts=True)
        assert per_layer.max() > 1, "no object repeated across the tiles of one layer"


def test_cube_lock_no_close_repeats_along_a_line_of_sight_within_a_layer(fake_runs):
    """
    Test that with orientation_lock="cube" two copies of the same particle that lie in nearly the same direction from
    the observer, and in the same layer, are at least a box length apart: the tiles of a layer share one
    orientation, so a layer is the snapshot box repeated periodically.

    Copies closer than a box length along a line of sight can only be in different layers, where the orientation
    changes at a tile face.
    """
    r_range = (110.0, 1610.0)
    lightcone = new_lightcone(LATTICE_SIM, None, "cube")
    snap_nr, ids, coords = particle_rows(place_particles(lightcone, redshift_at_distance(r_range)))

    r = np.linalg.norm(coords, axis=1)
    direction = coords / r[:, None]
    layer = np.max(np.abs(np.floor(coords / BOXSIZE + 0.5).astype(int)), axis=1)

    key = snap_nr.astype(np.int64) * 10**7 + ids.astype(np.int64)
    order = np.argsort(key, kind="stable")

    key, r, direction, layer = key[order], r[order], direction[order], layer[order]

    starts = np.flatnonzero(np.r_[True, key[1:] != key[:-1]])
    ends = np.r_[starts[1:], len(key)]

    cos_1deg = np.cos(np.deg2rad(1.0))
    close_across_layers = 0

    for start, end in zip(starts, ends):
        if end - start < 2:
            continue
        same_direction = direction[start:end] @ direction[start:end].T > cos_1deg
        closer_than_box = np.abs(r[start:end, None] - r[None, start:end]) < BOXSIZE
        same_layer = layer[start:end, None] == layer[None, start:end]
        close = np.triu(same_direction & closer_than_box, 1)
        assert not np.any(close & same_layer), "copies in one cube layer closer than a box length along a line of sight"

        close_across_layers += int(np.sum(close))

    # the shell crosses layers, where such repeats are possible (this is what the README warns of)
    assert close_across_layers > 0


def orientation_matrix(rot_angles, reflections):
    """
    Matrix of a tile's reflections and quarter turns, as applied to the snapshot coordinates.
    """
    from importlib import import_module

    orientation = import_module(snapshot_lightcone.__name__.rsplit(".", 1)[0] + ".snapshot_orientation")
    return orientation._build_rotation_matrix(rot_angles, order="xyz", degrees=True) @ np.diag(reflections)


def orientation_key(lightcone, tile):
    """
    The orientation of a tile as a hashable key: its matrix and its periodic shift.
    """
    rot_angles, reflections, shift = lightcone._snapshot_reorientation(tile)
    return tuple(np.rint(orientation_matrix(rot_angles, reflections)).astype(int).ravel()) + tuple(
        int(n) for n in shift
    )


# test the orientation tables read from a file and that their metadata is recorded correctly with every lightcone output
def tile_orientations(lightcone, extent=5):
    """
    The orientation key of every tile (n_x, n_y, n_z) with |n| <= extent.
    """
    tiles = [tuple(int(n) for n in t) for t in np.indices((2 * extent + 1,) * 3).reshape(3, -1).T - extent]
    return {tile: orientation_key(lightcone, tile) for tile in tiles}


def test_default_tables_from_a_file_are_unchanged(fake_runs, tmp_path):
    """
    Test that a lightcone made with the default tables written to a file is the same as one made from
    reading the hardcoded default table  a table. Must have the same orientation of every tile, and the same
    particles placed.
    """
    orientation = pytest.importorskip(snapshot_lightcone.__name__.rsplit(".", 1)[0] + ".snapshot_orientation")
    filename = tmp_path / "default_tables.yaml"
    orientation.write_orientation_tables(filename, tables=orientation.default_orientation_tables())

    without, with_file = (
        new_lightcone(HALO_SIM, None, None),
        new_lightcone(HALO_SIM, None, None, orientation_table=filename),
    )
    assert tile_orientations(without) == tile_orientations(with_file)
    assert without.orientation_table_fingerprint == with_file.orientation_table_fingerprint
    assert_same_particles(
        particle_rows(place_particles(with_file, (0.1, 0.2))),
        particle_rows(place_particles(without, (0.1, 0.2))),
    )


@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
def test_lightcone_with_generated_tables(fake_runs, tmp_path, orientation_lock):
    """
    Repeat above lattice test but for many many iterations of the oritentaion table.

    With a file of generated tables each tile reads the row of every table as with the default tables.
    The lattice is placed exactly once everywhere, and the same seed + lock make the same lightcone again.

    Checked for every tile of the shell, with an orientation_seed.
    Test that the points in the lattice are placed once, each from the snapshot.
    """
    orientation = pytest.importorskip(snapshot_lightcone.__name__.rsplit(".", 1)[0] + ".snapshot_orientation")
    filename = tmp_path / "tables.yaml"
    orientation.write_orientation_tables(filename, seed=1)
    tables = orientation.read_orientation_tables(filename)
    seed = 3

    lightcone = new_lightcone(LATTICE_SIM, None, orientation_lock, orientation_seed=seed, orientation_table=filename)

    if orientation_lock is None:
        orientations = tile_orientations(lightcone)
        assert len(set(orientations.values())) > 1000, "no more orientations than the default tables"

    # the lattice is placed exactly once everywhere: exactly the lattice points of the shell, each once
    r_range = (440.0, 1110.0)

    snap_nr, ids, coords = particle_rows(place_particles(lightcone, redshift_at_distance(r_range)))
    placed_idx, expected_idx = lattice_index(coords), lattice_index(lattice_in_shell(*r_range, None, None))
    unique_idx, counts = np.unique(placed_idx, axis=0, return_counts=True)
    assert np.all(counts == 1), f"{np.sum(counts > 1)} lattice points placed more than once"

    np.testing.assert_array_equal(unique_idx, np.unique(expected_idx, axis=0))

    # each point from the snapshot whose redshift range holds its distance from the observer
    z = redshift_at_distance(np.linalg.norm(coords, axis=1))
    assert len(np.unique(snap_nr)) > 1

    for snap in np.unique(snap_nr):
        z_lo, z_hi = snapshot_redshifts.snapshot_redshift_range(OUTPUT_REDSHIFTS, snap)
        assert np.all((z[snap_nr == snap] >= z_lo - 1e-6) & (z[snap_nr == snap] <= z_hi + 1e-6))

    # every tile of the shell takes the row (tile hash % number of rows) of the tables
    p1, p2, p3 = snapshot_lightcone.TILE_HASH_PRIMES
    n_rows = len(tables["QuarterTurns"])
    tiles = {record.tile for record in lightcone.last_shell.pieces}
    assert len(tiles) > 1

    for tile in tiles:
        if orientation_lock is None:
            hashed = tile[:3]
        elif orientation_lock == "cube":
            hashed = (0, 0, max(abs(int(n)) for n in tile[:3]))
        else:
            hashed = (0, 0, int(tile[3]))
        tile_hash = hashed[0] * p1 + hashed[1] * p2 + hashed[2] * p3 + seed * snapshot_lightcone.TILE_HASH_SEED_PRIME
        row = tile_hash % n_rows
        rot_angles, reflections, shift = lightcone._snapshot_reorientation(tile)
        np.testing.assert_array_equal(rot_angles, tables["QuarterTurns"][row] * 90)
        np.testing.assert_array_equal(reflections, tables["Reflections"][row])
        np.testing.assert_array_equal(shift, tables["CellShifts"][row])

    # the same tables, seed and lock make the same lightcone
    again = new_lightcone(LATTICE_SIM, None, orientation_lock, orientation_seed=seed, orientation_table=filename)

    assert_same_particles(particle_rows(place_particles(again, redshift_at_distance(r_range))), (snap_nr, ids, coords))


@pytest.mark.parametrize(
    "beam_vector, ang_radius_deg, orientation_lock, use_table",
    [
        pytest.param(None, None, "cube", False, id="all_sky_cube"),
        pytest.param((1, 2, 3), 20.0, None, True, id="beam_with_table"),
    ],
)
def test_outputs_carry_the_lightcone_settings(
    fake_runs, tmp_path, beam_vector, ang_radius_deg, orientation_lock, use_table
):
    """
    Test that the output lightcone carries the metadata that made it in .metadata so the exact same lightcone can
    be reproduced.

    Should store the:

        - orientation_seed
        - orientation_lock
        - orientation table (file and fingerprint)
        - simulation,
        - beam
        - redshift range

    The metadata should be the same when written to and read back from a .hdf5 file as attributes.

    """
    orientation = pytest.importorskip(snapshot_lightcone.__name__.rsplit(".", 1)[0] + ".snapshot_orientation")
    kwargs = {"orientation_seed": 7}

    if use_table:
        kwargs["orientation_table"] = tmp_path / "tables.yaml"
        orientation.write_orientation_tables(kwargs["orientation_table"], seed=2)

    lightcone = new_lightcone(HALO_SIM, beam_vector, orientation_lock, **kwargs, ang_radius_deg=ang_radius_deg)
    redshift_range = (0.05, 0.15)

    expected = {
        "lightcone_type": "SnapshotAllSky" if beam_vector is None else "SnapshotBeam",
        "boxsize_resolution": BOX_RES,
        "simulation_name": HALO_SIM,
        "orientation_seed": 7,
        "orientation_lock": "none" if orientation_lock is None else orientation_lock,
        "orientation_table": str(Path(kwargs["orientation_table"]).resolve()) if use_table else "default",
        "orientation_table_fingerprint": orientation.orientation_tables_fingerprint(
            orientation.read_orientation_tables(kwargs["orientation_table"])
            if use_table
            else orientation.default_orientation_tables()
        ),
        "ang_radius_deg": ang_radius_deg,
        "redshift_range": list(redshift_range),
    }

    def assert_settings(metadata, what):
        for name, value in expected.items():
            assert metadata[name] == value, f"{what}: {name} is {metadata[name]!r}, not {value!r}"
        if beam_vector is None:
            assert metadata["beam_vector"] is None
        else:
            np.testing.assert_allclose(metadata["beam_vector"], np.asarray(beam_vector) / np.linalg.norm(beam_vector))
        assert metadata["version"]

    shell = lightcone.place_snapshot_particles_in_shell(
        redshift_range, property_names=["ParticleIDs", "Coordinates"], particle_types=PTYPE
    )

    assert_settings(shell.metadata, "particles placed")
    assert_settings(shell[PTYPE].metadata, "particles of one type")

    numb_files, _ = lightcone.gather_files(PTYPE, redshift_range)

    assert_settings(
        lightcone.place_file_in_shell(0, PTYPE, ["ParticleIDs", "Coordinates"]).metadata,
        "particles placed file by file",
    )

    halos = lightcone.place_halos_in_shell(redshift_range, halo_format=fake_runs)
    assert len(halos["Lightcone/SnapshotNumber"]) > 0

    assert_settings(halos.metadata, "halos placed")

    # written to and read back from HDF5 attributes
    with h5py.File(tmp_path / "metadata.hdf5", "w") as f:
        snapshot_lightcone.write_lightcone_metadata(f, shell.metadata)
    with h5py.File(tmp_path / "metadata.hdf5", "r") as f:
        assert_settings(snapshot_lightcone.read_lightcone_metadata(f), "settings read back from HDF5")


# tests of the observer position: the observer is put at the cell corner nearest a position in the snapshot box, by a
# periodic shift of whole cells added to every tile before its rotation and reflection

# a position in the box of 8 cells of 125 Mpc per axis, its nearest cell corner and the shift it needs to move to the
# box centre (4 cells), n/2 - corner / cell size, in cells
OBSERVER = (330.0, 512.0, 760.0)
OBSERVER_CORNER = (375.0, 500.0, 750.0)
OBSERVER_TO_CENTRE = (1, 0, -2)
OTHER_OBSERVER = (100.0, 900.0, 30.0)
OTHER_OBSERVER_CORNER = (125.0, 875.0, 0.0)


def approx(corner):
    """A corner [Mpc] compared to 1e-6 Mpc: the fake snapshots' length unit is not exactly unyt's Mpc."""
    return pytest.approx(corner, abs=1e-6)


def observer_tile(orientation_lock):
    """The observer's tile, labelled with its layer for orientation_lock="sphere"."""
    return (0, 0, 0, 0) if orientation_lock == "sphere" else (0, 0, 0)


@pytest.mark.parametrize("orientation_seed", [0, 7])
@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
@pytest.mark.parametrize(
    "beam_vector, ang_radius_deg", [(None, None), ((1, 2, 3), 20.0)], ids=["all_sky", "beam_off_axis"]
)
def test_observer_at_the_nearest_cell_corner(
    fake_runs, beam_vector, ang_radius_deg, orientation_lock, orientation_seed
):
    """
    Test that the cell corner nearest the observer position is moved to the observer (the lightcone's origin), for
    any orientation lock and seed: with seed 7 the observer's tile has a shift of its own in the default table, which
    the observer's shift makes up for.

    The corner is only known once cell metadata is read: observer_snapshot_coords gives (position, None) before.
    """
    lightcone = new_lightcone(
        HALO_SIM,
        beam_vector,
        orientation_lock,
        ang_radius_deg=ang_radius_deg,
        orientation_seed=orientation_seed,
        observer_position=OBSERVER,
    )
    assert lightcone.observer_snapshot_coords == (OBSERVER, None)

    at_observer = lightcone.snapshot_to_lightcone(SNAPSHOTS[-1], [OBSERVER_CORNER], observer_tile(orientation_lock))
    np.testing.assert_allclose(at_observer, 0.0, atol=1e-6)
    assert lightcone.observer_snapshot_coords == (OBSERVER, approx(OBSERVER_CORNER))

    # a point one cell from the corner is one cell from the observer
    near = lightcone.snapshot_to_lightcone(
        SNAPSHOTS[-1], [np.add(OBSERVER_CORNER, (CELL_SIZE, 0.0, 0.0))], observer_tile(orientation_lock)
    )
    np.testing.assert_allclose(np.linalg.norm(near), CELL_SIZE, rtol=1e-6)


@pytest.mark.parametrize(
    "position, corner",
    [
        pytest.param((62.5, 187.5, 312.5), (125.0, 250.0, 375.0), id="cell_centres_go_up"),
        pytest.param((999.0, -1.0, 1062.5), (0.0, 0.0, 125.0), id="wrapped_into_the_box"),
        pytest.param((500.0, 500.0, 500.0), (500.0, 500.0, 500.0), id="box_centre"),
    ],
)
def test_observer_corner_ties_and_wrapping(fake_runs, position, corner):
    """
    Test that a position at a cell centre goes to the upper corner, and a position outside the box goes to the nearest
    corner of its periodic copy in the box, with a warning.
    """
    lightcone = new_lightcone(HALO_SIM, None, None, observer_position=position)
    outside = np.any(np.asarray(position) < 0.0) or np.any(np.asarray(position) >= BOXSIZE)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        lightcone.snapshot_to_lightcone(SNAPSHOTS[-1], [corner], (0, 0, 0))
    assert any("outside the snapshot box" in str(w.message) for w in caught) == outside
    assert lightcone.observer_snapshot_coords == (tuple(float(x) for x in position), approx(corner))


def test_observer_at_the_box_centre_is_the_default(fake_runs):
    """
    Test that an observer position at the box centre (with seed 0, whose observer's tile has no shift of its own)
    places the same particles as no observer position, with a shift of zero cells recorded.
    """
    redshift_range = (0.05, 0.15)
    default = particle_rows(place_particles(new_lightcone(HALO_SIM, None, None), redshift_range))
    placed = place_particles(
        new_lightcone(HALO_SIM, None, None, observer_position=(500.0, 500.0, 500.0)), redshift_range
    )
    assert_same_particles(particle_rows(placed), default)
    assert placed.metadata["observer_cell_shift"] == [0, 0, 0]


def not_reoriented_wrong_ids_with_shift(ids, coords, cell_shift):
    """
    not_reoriented_wrong_ids, for every tile shifted by cell_shift [cells]: a point at lightcone position c comes from
    the box position (c + L/2 - shift) modulo L.
    """
    shift = np.asarray(cell_shift) * CELL_SIZE
    wrapped = np.mod(coords + 0.5 * BOXSIZE - shift, BOXSIZE)
    return int(np.sum(np.any(np.abs(wrapped - lattice_positions()[ids]) > 1e-6, axis=1)))


@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
@pytest.mark.parametrize(
    "beam_vector, ang_radius_deg, r_range",
    [
        pytest.param(None, None, (440.0, 1110.0), id="all_sky"),
        pytest.param((1, 2, 3), 25.0, (110.0, 1610.0), id="beam_off_axis"),
    ],
)
def test_not_reoriented_lattice_with_an_observer_position(
    fake_run_dir, fake_runs, tmp_path, beam_vector, ang_radius_deg, r_range, orientation_lock
):
    """
    Test that with the no-reorientation table every tile is shifted by the same whole number of cells, so the
    lightcone is still made of exact periodic replicas for every lock.

    Every lattice point needs to be placed exactly once, carrying the ID of the box position it was shifted from.
    """
    table = unchanged_orientation_table(tmp_path)
    expected_idx = np.unique(lattice_index(lattice_in_shell(*r_range, beam_vector, ang_radius_deg)), axis=0)

    for kind in ("particles", "halos"):
        lightcone = new_lightcone(
            LATTICE_SIM,
            beam_vector,
            orientation_lock,
            orientation_table=table,
            ang_radius_deg=ang_radius_deg,
            observer_position=OBSERVER,
        )

        snap_nr, ids, coords = place_lattice(lightcone, redshift_at_distance(r_range), kind, fake_run_dir)
        unique_idx, counts = np.unique(lattice_index(coords), axis=0, return_counts=True)
        assert np.all(counts == 1), f"{kind}: {np.sum(counts > 1)} lattice points placed more than once"

        np.testing.assert_array_equal(unique_idx, expected_idx)

        assert not_reoriented_wrong_ids_with_shift(ids, coords, OBSERVER_TO_CENTRE) == 0, kind
        assert lightcone.observer_snapshot_coords == (OBSERVER, approx(OBSERVER_CORNER))


@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
def test_halos_placed_as_particles_with_an_observer_position(fake_runs, orientation_lock):
    """
    Test that with an observer position halos are still placed exactly as the particles at their centres.
    """
    halo_rows, particle_rows = place_halos_and_particles(
        fake_runs, (1, 2, 3), 15.0, (0.05, 0.25), orientation_lock, edge=False, observer_position=OBSERVER
    )
    assert len(halo_rows[0]) > 0
    assert_same_rows(halo_rows, particle_rows)


@pytest.mark.parametrize("orientation_lock", [None, "cube", "sphere"])
def test_beam_is_part_of_all_sky_with_an_observer_position(fake_runs, orientation_lock):
    """
    Test that a beam is exactly the part of the all-sky lightcone inside its cone with the same observer position.
    """
    redshift_range, ang_radius_deg, beam_vector = (0.1, 0.2), 20.0, (1, 2, 3)
    kwargs = {"observer_position": OBSERVER, "orientation_seed": 7}

    all_sky = particle_rows(place_particles(new_lightcone(HALO_SIM, None, orientation_lock, **kwargs), redshift_range))

    beam = particle_rows(
        place_particles(
            new_lightcone(HALO_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg, **kwargs),
            redshift_range,
        )
    )

    beam_vec = np.asarray(beam_vector, dtype=float) / np.linalg.norm(beam_vector)

    in_cone = all_sky[2] @ beam_vec / np.linalg.norm(all_sky[2], axis=1) >= np.cos(np.deg2rad(ang_radius_deg))

    assert len(beam[0]) > 0
    assert_same_particles(tuple(a[in_cone] for a in all_sky), beam)


def test_file_by_file_placement_with_an_observer_position(fake_runs):
    """
    Test, with an observer position, placing the particles one file at a time (gather_files and
    place_file_in_shell) gives exactly the particles placed all at once, with the observer in the metadata.
    """
    redshift_range = (0.05, 0.15)
    lightcone = new_lightcone(HALO_SIM, (1, 2, 3), "cube", ang_radius_deg=20.0, observer_position=OBSERVER)
    whole = particle_rows(place_particles(lightcone, redshift_range))

    numb_files, files = lightcone.gather_files(PTYPE, redshift_range)
    assert numb_files > 0

    per_file = []
    for file_number in range(numb_files):
        particles = lightcone.place_file_in_shell(file_number, PTYPE, ["ParticleIDs", "Coordinates"])
        assert particles.metadata["observer_position"] == list(OBSERVER)
        assert particles.metadata["observer_corner"] == approx(list(OBSERVER_CORNER))
        if particles:
            particles["SnapshotNumber"] = unyt.unyt_array(
                np.full(len(particles["ParticleIDs"]), files[file_number].snap_nr), "dimensionless"
            )
            per_file.append({name: particles[name].copy() for name in ("SnapshotNumber", "ParticleIDs", "Coordinates")})

    combined = {name: np.concatenate([d[name] for d in per_file]) for name in per_file[0]}

    assert_same_particles(particle_rows(combined), whole)


def test_observer_position_is_set_when_the_lightcone_is_made(fake_runs):
    """
    Test that the observer position is only given when the lightcone is defined.
    """
    with pytest.raises(ValueError, match="observer_position"):
        new_lightcone(HALO_SIM, None, None, observer_position=(1.0, 2.0))

    with pytest.raises(ValueError, match="observer_position"):
        new_lightcone(HALO_SIM, None, None, observer_position=(1.0, np.inf, 2.0))

    lightcone = new_lightcone(HALO_SIM, None, None, observer_position=OBSERVER)
    for method in (
        "gather_files",
        "place_snapshot_particles_in_shell",
        "gather_halo_catalogues",
        "place_halos_in_shell",
    ):
        assert "observer_position" not in inspect.signature(getattr(lightcone, method)).parameters, method

    # particles and haloes of the same lightcone share its observer
    lightcone.place_halos_in_shell((0.05, 0.15), halo_format=fake_runs)
    lightcone.gather_files(PTYPE, (0.05, 0.15))

    assert lightcone.observer_snapshot_coords == (OBSERVER, approx(OBSERVER_CORNER))


def test_observer_position_in_the_metadata(fake_runs, tmp_path):
    """
    Test that the observer position, the corner it was put in and the shift of every tile are recorded in the
    metadata of every output, and read back from an HDF5 file.
    """
    lightcone = new_lightcone(HALO_SIM, None, None, orientation_seed=7, observer_position=OBSERVER)
    placed = place_particles(lightcone, (0.05, 0.15))
    metadata = placed.metadata

    assert metadata["observer_position"] == list(OBSERVER)
    assert metadata["observer_corner"] == approx(list(OBSERVER_CORNER))

    # the shift moves the corner to the box centre, after the observer's tile's own shift (seed 7)
    _, _, tile_shift = lightcone._snapshot_reorientation((0, 0, 0))
    tile_shift = np.asarray(tile_shift) * (NCELLS_AXIS // 8)
    expected_shift = np.mod(np.asarray(OBSERVER_TO_CENTRE) - tile_shift, NCELLS_AXIS)

    assert metadata["observer_cell_shift"] == [int(k) for k in expected_shift]

    with h5py.File(tmp_path / "metadata.hdf5", "w") as f:
        snapshot_lightcone.write_lightcone_metadata(f, metadata)

    with h5py.File(tmp_path / "metadata.hdf5", "r") as f:
        read = snapshot_lightcone.read_lightcone_metadata(f)

    for name in ("observer_position", "observer_corner", "observer_cell_shift"):
        assert read[name] == metadata[name], name

    without = place_particles(new_lightcone(HALO_SIM, None, None), (0.05, 0.15)).metadata

    assert without["observer_position"] is None and without["observer_corner"] is None
    assert without["observer_cell_shift"] is None


@pytest.mark.parametrize("kind", ["particles", "halos"])
def test_mpi_with_an_observer_position_matches_serial(fake_run_dir, fake_runs, tmp_path, kind):
    """
    Test that with an observer position, the particles and haloes placed on 3 MPI ranks are those placed in serial.
    """
    pytest.importorskip("mpi4py")
    mpiexec = mpiexec_command()

    if mpiexec is None:
        pytest.skip("mpiexec is not available")

    beam_vector, ang_radius_deg, redshift_range, orientation_lock = (1, 2, 3), 20.0, (0.05, 0.3), "cube"

    args = dict(
        run_dir=str(fake_run_dir),
        sim_name=HALO_SIM,
        beam_vector=beam_vector,
        ang_radius_deg=ang_radius_deg,
        redshift_range=redshift_range,
        orientation_lock=orientation_lock,
        redistribute=False,
        soap_chunk_size=1000,
        observer_position=list(OBSERVER),
        output=str(tmp_path / "placed"),
    )

    script = "mpi_place_particles.py" if kind == "particles" else "mpi_place_halos.py"
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
    run = subprocess.run(
        [mpiexec, "-n", "3", sys.executable, str(Path(__file__).parent / script), json.dumps(args)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )

    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]

    ranks = [np.load(tmp_path / f"placed.{rank}.npz") for rank in range(3)]

    lightcone = new_lightcone(
        HALO_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg, observer_position=OBSERVER
    )

    if kind == "particles":
        snap_nr, ids, coords = (np.concatenate([rank[name] for rank in ranks]) for name in ("snap_nr", "ids", "coords"))
        order = np.lexsort((coords[:, 2], coords[:, 1], coords[:, 0], ids, snap_nr))
        serial = particle_rows(place_particles(lightcone, redshift_range))

        assert len(serial[0]) > 0

        assert_same_particles((snap_nr[order], ids[order], coords[order]), serial)

    else:
        snap_nr, index, centre = (
            np.concatenate([rank[name] for rank in ranks]) for name in ("snap_nr", "index", "centre")
        )

        halos = lightcone.place_halos_in_shell(redshift_range, halo_format=soap_format(fake_run_dir))

        serial_snap = halos["Lightcone/SnapshotNumber"].value.astype(int)
        serial_index = halos["InputHalos/HaloCatalogueIndex"].value.astype(int)
        serial_centre = halos["Lightcone/HaloCentre"].to_value("Mpc")

        assert len(serial_index) > 0

        order, serial_order = np.lexsort((index, snap_nr)), np.lexsort((serial_index, serial_snap))

        np.testing.assert_array_equal(snap_nr[order], serial_snap[serial_order])
        np.testing.assert_array_equal(index[order], serial_index[serial_order])
        np.testing.assert_allclose(centre[order], serial_centre[serial_order], atol=1e-6)


@pytest.fixture(scope="module")
def halos_of_several_snapshots(fake_runs):
    """
    Return a Simulation object for the fake SOAP catalogues and the haloes from a beam lightcone spanning several
    snapshots.
    """
    lightcone = new_lightcone(HALO_SIM, (1, 2, 3), "cube", ang_radius_deg=20.0, observer_position=OBSERVER)
    halos = lightcone.place_halos_in_shell((0.05, 0.25), halo_format=fake_runs)
    assert len(np.unique(halos["Lightcone/SnapshotNumber"].value)) > 1
    return lightcone.simulation.with_paths(soap_format=fake_runs), halos


def halos_of(halos, keep):
    """Return the haloes selected by keep and their metadata."""
    return snapshot_lightcone.LightconeOutput({name: values[keep] for name, values in halos.items()}, halos.metadata)


@pytest.mark.parametrize("given", [None, "int", "numpy int"])
def test_halo_file_soap_catalogue_from_simulation(halos_of_several_snapshots, fake_runs, tmp_path, given):
    """
    Test that write_halo_lightcone_file with simulation= reads the SOAP catalogue of the haloes' snapshot, found from
    the haloes or given as a Python or NumPy integer (as read from Lightcone/SnapshotNumber).
    """
    simulation, halos = halos_of_several_snapshots
    snap_nr = halos["Lightcone/SnapshotNumber"].value.astype(np.int64)[0]
    one_snapshot = halos_of(halos, halos["Lightcone/SnapshotNumber"].value == snap_nr)
    snapshot_number = {None: None, "int": int(snap_nr), "numpy int": snap_nr}[given]

    assert simulation.soap_file(int(snap_nr)) == fake_runs.format(snap_nr=int(snap_nr))
    snapshot_lightcone.write_halo_lightcone_file(
        tmp_path / "halos.hdf5", one_snapshot, simulation=simulation, snapshot_number=snapshot_number
    )
    with h5py.File(tmp_path / "halos.hdf5", "r") as f, h5py.File(fake_runs.format(snap_nr=int(snap_nr)), "r") as soap:
        for group in ("Cosmology", "Units"):  # the attributes copied from the SOAP catalogue
            assert set(f[group].attrs) == set(soap[group].attrs) != set()
        assert len(f["Lightcone/HaloCentre"]) == len(one_snapshot["Lightcone/HaloCentre"])


@pytest.mark.parametrize("given", [None, "lowest redshift", "highest redshift"])
def test_halo_file_of_several_snapshots(halos_of_several_snapshots, fake_runs, tmp_path, monkeypatch, given):
    """
    Test that haloes of several snapshots are all written to one file with simulation= the same way as when
    soap_filename=, with the attributes of the SOAP catalogue of the snapshot_number given, or by default of the lowest
    redshift snapshot.
    """
    simulation, halos = halos_of_several_snapshots
    snapshots = np.unique(halos["Lightcone/SnapshotNumber"].value.astype(int))
    redshifts = dict(zip(*simulation.snapshot_redshifts()))

    lowest_redshift = min(snapshots, key=lambda snap_nr: redshifts[snap_nr])
    assert lowest_redshift == snapshots[-1] and redshifts[snapshots[0]] > redshifts[lowest_redshift]

    snapshot_number = {None: None, "lowest redshift": lowest_redshift, "highest redshift": snapshots[0]}[given]
    expected_soap = fake_runs.format(snap_nr=int(lowest_redshift if snapshot_number is None else snapshot_number))

    opened = []
    open_file = snapshot_lightcone.hdf5stream_reader.open_file
    monkeypatch.setattr(
        snapshot_lightcone.hdf5stream_reader,
        "open_file",
        lambda filename, *args, **kwargs: opened.append(str(filename)) or open_file(filename, *args, **kwargs),
    )
    by_simulation, by_filename = tmp_path / "simulation.hdf5", tmp_path / "soap_filename.hdf5"
    snapshot_lightcone.write_halo_lightcone_file(
        by_simulation, halos, simulation=simulation, snapshot_number=snapshot_number
    )
    assert set(opened) == {expected_soap}

    snapshot_lightcone.write_halo_lightcone_file(by_filename, halos, soap_filename=expected_soap)

    with h5py.File(by_simulation, "r") as f, h5py.File(by_filename, "r") as reference:
        written = np.unique(f["Lightcone/SnapshotNumber"][...].astype(int))
        np.testing.assert_array_equal(written, snapshots)
        assert len(f["Lightcone/HaloCentre"]) == len(halos["Lightcone/HaloCentre"])

        for name in ("Lightcone/HaloCentre", "Lightcone/SnapshotNumber", "Index/NumHalosPerPixel"):
            np.testing.assert_array_equal(f[name][...], reference[name][...])


def test_halo_file_without_haloes_with_snapshot_number(halos_of_several_snapshots, fake_runs, tmp_path):
    """
    Test a halo lightcone file with no haloes is written when the snapshot number is given and fails when it is not.
    """
    simulation, halos = halos_of_several_snapshots
    no_halos = halos_of(halos, np.zeros(len(halos["Lightcone/SnapshotNumber"]), dtype=bool))
    snap_nr = int(halos["Lightcone/SnapshotNumber"].value[0])

    with pytest.raises(ValueError, match="there are no haloes: give snapshot_number="):
        snapshot_lightcone.write_halo_lightcone_file(tmp_path / "none.hdf5", no_halos, simulation=simulation)

    snapshot_lightcone.write_halo_lightcone_file(
        tmp_path / "empty.hdf5", no_halos, simulation=simulation, snapshot_number=snap_nr
    )
    with h5py.File(tmp_path / "empty.hdf5", "r") as f:
        assert len(f["Lightcone/HaloCentre"]) == 0
        assert np.sum(f["Index/NumHalosPerPixel"][...]) == 0


@pytest.mark.parametrize(
    "snapshot_number, error, match",
    [
        (2.0, ValueError, r"The snapshot_number given \(2.0\) is not one of the haloes' snapshots"),
        ("77", ValueError, "snapshot_number must be an integer, not '77'"),
        (True, ValueError, "snapshot_number must be an integer, not True"),
        (10**6, ValueError, r"The snapshot_number given \(1000000\) is not one of the haloes' snapshots"),
    ],
)
def test_halo_file_snapshot_number_refused(halos_of_several_snapshots, tmp_path, snapshot_number, error, match):
    """
    Test that write_halo_lightcone_file with simulation= refuses a snapshot number that isn't an integer or float and
    when it isn't a snapshot of the haloes, without writing a file.
    """
    simulation, halos = halos_of_several_snapshots
    with pytest.raises(error, match=match):
        snapshot_lightcone.write_halo_lightcone_file(
            tmp_path / "halos.hdf5", halos, simulation=simulation, snapshot_number=snapshot_number
        )
    assert not (tmp_path / "halos.hdf5").exists()


def test_halo_file_simulation_or_soap_filename(halos_of_several_snapshots, fake_runs, tmp_path):
    """Test that write_halo_lightcone_file takes the simulation or the SOAP catalogue's filename, not both."""
    simulation, halos = halos_of_several_snapshots
    with pytest.raises(TypeError, match="not both"):
        snapshot_lightcone.write_halo_lightcone_file(
            tmp_path / "halos.hdf5", halos, simulation=simulation, soap_filename=fake_runs.format(snap_nr=0)
        )
    with pytest.raises(TypeError, match="needs the haloes' SOAP catalogue"):
        snapshot_lightcone.write_halo_lightcone_file(tmp_path / "halos.hdf5", halos)


def test_observer_written_to_the_output_files(fake_runs, tmp_path):
    """
    Test that the observer position, its cell corner and the shift of every tile are written with the rest of the
    metadata to the files SWIFTLET writes.
    """
    from swiftlet.repeat_check import find_close_cell_repeats, write_close_repeats

    lightcone = new_lightcone(HALO_SIM, (1, 2, 3), "cube", ang_radius_deg=20.0, observer_position=OBSERVER)
    halos = lightcone.place_halos_in_shell((0.05, 0.25), halo_format=fake_runs)
    expected = {name: halos.metadata[name] for name in ("observer_position", "observer_corner", "observer_cell_shift")}

    assert expected["observer_position"] == list(OBSERVER)
    assert expected["observer_corner"] == approx(list(OBSERVER_CORNER))
    assert expected["observer_cell_shift"] is not None

    def assert_observer_written(hdf5_object, what):
        read = snapshot_lightcone.read_lightcone_metadata(hdf5_object)
        assert read["observer_position"] == expected["observer_position"], what
        assert read["observer_corner"] == approx(expected["observer_corner"]), what
        assert read["observer_cell_shift"] == expected["observer_cell_shift"], what

    # the halos of one snapshot, in a halo lightcone file
    snap_nr = int(halos["Lightcone/SnapshotNumber"].value[0])
    keep = halos["Lightcone/SnapshotNumber"].value == snap_nr
    one_snapshot = snapshot_lightcone.LightconeOutput({k: v[keep] for k, v in halos.items()}, halos.metadata)

    snapshot_lightcone.write_halo_lightcone_file(
        tmp_path / "halos.hdf5",
        one_snapshot,
        soap_filename=fake_runs.format(snap_nr=snap_nr),
        properties={},
        metadata=one_snapshot.metadata,
    )

    with h5py.File(tmp_path / "halos.hdf5", "r") as f:
        assert_observer_written(f["Lightcone"], "halo lightcone file")

    # a close repeat report of the same lightcone
    report = find_close_cell_repeats(lightcone, (0.05, 0.1), warn=False)

    write_close_repeats(tmp_path / "repeats.hdf5", report, lightcone, (0.05, 0.1), ang_radius_deg=20.0)

    with h5py.File(tmp_path / "repeats.hdf5", "r") as f:
        assert_observer_written(f["lightcone"], "close repeat report")
