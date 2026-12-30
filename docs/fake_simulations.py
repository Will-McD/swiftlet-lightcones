#!/bin/env python
"""
Fake FLAMINGO and COLIBRE simulations for testing documentation code blocks.

Each simulation has the label used in the documentation, and its snapshots, SOAP catalogues and output list are laid
out as the installed suites expect, so ``Simulation.from_label(...)`` finds them once SWIFTLET_FLAMINGO_DIR and
SWIFTLET_COLIBRE_DIR point at the directory written. Particles and haloes are randomly placed.

The redshift 0 snapshot also has a whole-snapshot file, written with swiftsimio's Writer so that swiftsimio can load
it, as BeamProjection does.
"""

from pathlib import Path
import numpy as np
import h5py
import swiftsimio
from swiftsimio.metadata.writer.unit_systems import cosmo_units
from swiftsimio.objects import cosmo_array
from swiftlet.simulation_suites import OUTPUT_LIST_NAME, write_output_list

# (suite, box_res, sim_name, boxsize [Mpc]) of the simulations the documentation uses
SIMULATIONS = (
    ("flamingo", "L1000N0900", "HYDRO_FIDUCIAL", 1000.0),
    ("flamingo", "L1000N1800", "HYDRO_FIDUCIAL", 1000.0),
    ("flamingo", "L1000N0900", "L1_m10", 1000.0),  # the runs on the hdfstream server
    ("flamingo", "L1000N1800", "L1_m9", 1000.0),
    ("colibre", "L0400N3008", "Thermal", 400.0),
)

# snapshot redshifts, in order of snapshot number: 0.05 apart, as MAX_SNAPSHOT_SPACING allows
REDSHIFTS = np.round(np.arange(0.5, -0.01, -0.05), 2)

NCELLS_AXIS = 8
NFILES = 2
NPART = {"PartType0": 4000, "PartType1": 4000}  # particles of each type in each snapshot
NHALOS = 1000  # haloes in each SOAP catalogue
# more for the quick start's run, as its narrow beam to z = 0.1 holds only 1 in 2000 of the haloes of its shell
NHALOS_OF = {"L1_m10": 50_000}

MPC_CM = 3.08567758e24
UNITS_CGS = {
    "Unit length in cgs (U_L)": MPC_CM,
    "Unit mass in cgs (U_M)": 1.98841e43,
    "Unit time in cgs (U_t)": 3.08567758e19,
    "Unit temperature in cgs (U_T)": 1.0,
    "Unit current in cgs (U_I)": 1.0,
}

# units of the datasets: exponents of (length, mass, time, temperature) and of the scale factor a
DATASET_UNITS = {
    "Coordinates": ((1, 0, 0, 0), 1),
    "Velocities": ((1, 0, -1, 0), 0),
    "Masses": ((0, 1, 0, 0), 0),
    "ParticleIDs": ((0, 0, 0, 0), 0),
    "SmoothingLengths": ((1, 0, 0, 0), 1),
    "Temperatures": ((0, 0, 0, 1), 0),
}


def set_unit_attrs(dataset, exponents, a_exponent, redshift):
    """
    Give a dataset the unit attrs of SWIFT snapshots and SOAP catalogues.

    :param  dataset:    the dataset
    :type   dataset:    h5py.Dataset
    :param  exponents:  exponents of the length, mass, time and temperature units
    :type   exponents:  tuple
    :param  a_exponent: exponent of the scale factor
    :type   a_exponent: int
    :param  redshift:   redshift of the snapshot
    :type   redshift:   float
    """
    length, mass, time, temperature = exponents
    for symbol, exponent in zip("LMtTI", (length, mass, time, temperature, 0)):
        dataset.attrs[f"U_{symbol} exponent"] = [float(exponent)]
    dataset.attrs["a-scale exponent"] = [float(a_exponent)]
    dataset.attrs["h-scale exponent"] = [0.0]
    cgs = np.prod(
        [
            UNITS_CGS[f"Unit {name} in cgs (U_{symbol})"] ** exponent
            for name, symbol, exponent in zip(("length", "mass", "time", "temperature"), "LMtT", exponents)
        ]
    )
    dataset.attrs["Conversion factor to CGS (not including cosmological corrections)"] = [cgs]
    dataset.attrs["Conversion factor to physical CGS (including cosmological corrections)"] = [
        cgs * (1.0 + redshift) ** -a_exponent
    ]


def write_metadata(f, redshift, boxsize):
    """
    Header, cosmology, units and physical constants.

    :param  f:          the file
    :type   f:          h5py.File
    :param  redshift:   redshift of the snapshot
    :type   redshift:   float
    :param  boxsize:    side length of the box [Mpc]
    :type   boxsize:    float
    """
    header = f.require_group("Header")
    header.attrs["BoxSize"] = [boxsize] * 3
    header.attrs["Redshift"] = [redshift]
    header.attrs["Scale-factor"] = [1.0 / (1.0 + redshift)]
    header.attrs["Dimension"] = [3]

    cosmology = f.create_group("Cosmology")
    a = 1.0 / (1.0 + redshift)
    for name, value in {
        "Redshift": redshift,
        "Scale-factor": a,
        "h": 0.68,
        "H0 [internal units]": 68.0,  # km/s/Mpc, in 1 / (the internal time unit)
        "Omega_m": 0.3,
        "Omega_lambda": 0.7,
        "Omega_b": 0.05,
        "Omega_r": 0.0,
        "Omega_k": 0.0,
        "w_0": -1.0,
        "w_a": 0.0,
        "T_CMB_0 [K]": 2.7255,
        "N_eff": 3.04,
    }.items():
        cosmology.attrs[name] = [value]

    for group_name in ("Units", "InternalCodeUnits"):
        group = f.create_group(group_name)
        for name, value in UNITS_CGS.items():
            group.attrs[name] = [value]

    constants = f.create_group("PhysicalConstants/CGS")
    constants.attrs["parsec"] = [3.08567758e18]
    constants.attrs["solar_mass"] = [1.98841e33]
    constants.attrs["newton_G"] = [6.674e-8]


def write_snapshot(snapshot_format, snap_nr, redshift, boxsize, rng):
    """
    Write one snapshot of gas and dark matter particles at random positions, split over files by cell.

    :param  snapshot_format:    formatted path of the snapshot files, with {snap_nr} and {file_nr}
    :type   snapshot_format:    str
    :param  snap_nr:            snapshot number
    :type   snap_nr:            int
    :param  redshift:           redshift of the snapshot
    :type   redshift:           float
    :param  boxsize:            side length of the box [Mpc]
    :type   boxsize:            float
    :param  rng:                random numbers
    :type   rng:                numpy.random.Generator
    """
    cell_size = boxsize / NCELLS_AXIS
    centres = (np.indices((NCELLS_AXIS,) * 3).reshape(3, -1).T + 0.5) * cell_size
    nr_cells = len(centres)
    cell_file = np.arange(nr_cells) % NFILES

    particles = {}
    for ptype, npart in NPART.items():
        pos = rng.uniform(0, boxsize, (npart, 3))
        cell_idx = np.minimum(np.floor(pos / cell_size).astype(int), NCELLS_AXIS - 1)
        cell = (cell_idx[:, 0] * NCELLS_AXIS + cell_idx[:, 1]) * NCELLS_AXIS + cell_idx[:, 2]
        counts = np.bincount(cell, minlength=nr_cells)
        offsets = np.zeros(nr_cells, dtype=int)
        for file_nr in range(NFILES):
            file_cells = np.flatnonzero(cell_file == file_nr)
            offsets[file_cells] = np.cumsum(counts[file_cells]) - counts[file_cells]
        data = {
            "Coordinates": pos,
            "Velocities": rng.normal(0, 300, (npart, 3)),
            "Masses": np.full(npart, 1.0e-1),  # 10^9 Msun
            "ParticleIDs": np.arange(npart),
        }
        if ptype == "PartType0":
            data["SmoothingLengths"] = np.full(npart, 0.5)
            data["Temperatures"] = 10 ** rng.uniform(4, 7, npart)
        particles[ptype] = (cell, counts, offsets, data)

    Path(snapshot_format.format(snap_nr=snap_nr, file_nr=0)).parent.mkdir(parents=True, exist_ok=True)
    for file_nr in range(NFILES):
        file_cells = np.flatnonzero(cell_file == file_nr)
        with h5py.File(snapshot_format.format(snap_nr=snap_nr, file_nr=file_nr), "w") as f:
            write_metadata(f, redshift, boxsize)
            # the SPH kernel, which maps read from the snapshots
            f.create_group("HydroScheme").attrs["Kernel function"] = np.bytes_("Wendland C2")
            npart_file = np.zeros(7, dtype=np.int64)
            npart_total = np.zeros(7, dtype=np.int64)

            cells = f.create_group("Cells/Meta-data")
            cells.attrs["nr_cells"] = [nr_cells]
            cells.attrs["dimension"] = [NCELLS_AXIS] * 3
            cells.attrs["size"] = [cell_size] * 3
            f["Cells/Centres"] = centres

            for ptype, (cell, counts, offsets, data) in particles.items():
                ptype_nr = int(ptype[-1])
                in_file = np.concatenate([np.flatnonzero(cell == c) for c in file_cells])
                npart_file[ptype_nr] = len(in_file)
                npart_total[ptype_nr] = len(cell)
                f[f"Cells/Files/{ptype}"] = cell_file
                f[f"Cells/OffsetsInFile/{ptype}"] = offsets
                f[f"Cells/Counts/{ptype}"] = counts
                group = f.create_group(ptype)
                for name, values in data.items():
                    exponents, a_exponent = DATASET_UNITS[name]
                    set_unit_attrs(group.create_dataset(name, data=values[in_file]), exponents, a_exponent, redshift)

            f["Header"].attrs["NumFilesPerSnapshot"] = [NFILES]
            f["Header"].attrs["NumPart_ThisFile"] = npart_file
            f["Header"].attrs["NumPart_Total"] = npart_total
            f["Header"].attrs["NumPart_Total_HighWord"] = np.zeros(7, dtype=np.int64)


def write_whole_snapshot(filename, boxsize, rng):
    """
    Write a redshift 0 snapshot in one file that swiftsimio can load.

    :param  filename:   path of the file
    :type   filename:   str
    :param  boxsize:    side length of the box [Mpc]
    :type   boxsize:    float
    :param  rng:        random numbers
    :type   rng:        numpy.random.Generator
    """

    def comoving(values, units, scale_exponent):
        return cosmo_array(values, units, comoving=True, scale_factor=1.0, scale_exponent=scale_exponent)

    cell_size = boxsize / NCELLS_AXIS
    nr_cells = NCELLS_AXIS**3
    writer = swiftsimio.Writer(unit_system=cosmo_units, boxsize=comoving([boxsize] * 3, "Mpc", 1))
    counts = {}
    for ptype, particles in (("PartType0", writer.gas), ("PartType1", writer.dark_matter)):
        npart = NPART[ptype]
        pos = rng.uniform(0, boxsize, (npart, 3))
        cell_idx = np.minimum(np.floor(pos / cell_size).astype(int), NCELLS_AXIS - 1)
        cell = (cell_idx[:, 0] * NCELLS_AXIS + cell_idx[:, 1]) * NCELLS_AXIS + cell_idx[:, 2]
        order = np.argsort(cell, kind="stable")
        counts[ptype] = np.bincount(cell, minlength=nr_cells)
        particles.coordinates = comoving(pos[order], "Mpc", 1)
        particles.velocities = comoving(np.zeros((npart, 3)), "km/s", 0)
        particles.masses = comoving(np.full(npart, 1.0e9), "Msun", 0)
        if ptype == "PartType0":
            particles.internal_energy = comoving(np.full(npart, 1.0e4), "km**2/s**2", -2)
            particles.generate_smoothing_lengths()
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    writer.write(str(filename))

    # the cell metadata swiftsimio uses to load a region of the box
    with h5py.File(filename, "a") as f:
        cells = f.create_group("Cells/Meta-data")
        cells.attrs["nr_cells"] = [nr_cells]
        cells.attrs["dimension"] = [NCELLS_AXIS] * 3
        cells.attrs["size"] = [cell_size] * 3
        f["Cells/Centres"] = (np.indices((NCELLS_AXIS,) * 3).reshape(3, -1).T + 0.5) * cell_size
        for ptype, ptype_counts in counts.items():
            f[f"Cells/Counts/{ptype}"] = ptype_counts
            f[f"Cells/OffsetsInFile/{ptype}"] = np.cumsum(ptype_counts) - ptype_counts
            f[f"Cells/Files/{ptype}"] = np.zeros(nr_cells, dtype=int)


def write_soap_catalogue(filename, redshift, boxsize, rng, nr_halos=NHALOS):
    """
    Write a SOAP catalogue of haloes at random positions.

    :param  filename:   path of the catalogue
    :type   filename:   str
    :param  redshift:   redshift of the snapshot
    :type   redshift:   float
    :param  boxsize:    side length of the box [Mpc]
    :type   boxsize:    float
    :param  rng:        random numbers
    :type   rng:        numpy.random.Generator
    :param  nr_halos:   number of haloes
    :type   nr_halos:   int
    """
    Path(filename).parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(filename, "w") as f:
        write_metadata(f, redshift, boxsize)
        properties = {
            "InputHalos/HaloCentre": (rng.uniform(0, boxsize, (nr_halos, 3)), (1, 0, 0, 0), 1),
            "InputHalos/HaloCatalogueIndex": (np.arange(nr_halos), (0, 0, 0, 0), 0),
            "InputHalos/IsCentral": (rng.integers(0, 2, nr_halos), (0, 0, 0, 0), 0),
            "SO/200_crit/TotalMass": (10 ** rng.uniform(1, 5, nr_halos), (0, 1, 0, 0), 0),  # 10^11 - 10^15 Msun
        }
        for name, (values, exponents, a_exponent) in properties.items():
            set_unit_attrs(f.create_dataset(name, data=values), exponents, a_exponent, redshift)


def write_fake_simulations(directory):
    """
    Write the fake simulations to directory/<suite>/<box_res>/<sim_name>.

    Returns {suite name: its directory}, the values to give SWIFTLET_FLAMINGO_DIR and SWIFTLET_COLIBRE_DIR.

    :param  directory:  where to write the simulations
    :type   directory:  str or pathlib.Path
    """
    directory = Path(directory)
    suite_dirs = {}
    for seed, (suite, box_res, sim_name, boxsize) in enumerate(SIMULATIONS):
        rng = np.random.default_rng(seed)
        suite_dirs[suite] = directory / suite
        sim_dir = directory / suite / box_res / sim_name
        sim_dir.mkdir(parents=True, exist_ok=True)
        write_output_list(sim_dir / OUTPUT_LIST_NAME, REDSHIFTS)
        snapshot_format = str(sim_dir / f"snapshots/{suite}_{{snap_nr:04d}}/{suite}_{{snap_nr:04d}}.{{file_nr}}.hdf5")
        for snap_nr, redshift in enumerate(REDSHIFTS):
            write_snapshot(snapshot_format, snap_nr, redshift, boxsize, rng)
            write_soap_catalogue(
                sim_dir / f"SOAP-HBT/halo_properties_{snap_nr:04d}.hdf5",
                redshift,
                boxsize,
                rng,
                NHALOS_OF.get(sim_name, NHALOS),
            )
        z0_snapshot = len(REDSHIFTS) - 1
        write_whole_snapshot(
            sim_dir / f"snapshots/{suite}_{z0_snapshot:04d}/{suite}_{z0_snapshot:04d}.hdf5", boxsize, rng
        )
    return suite_dirs
