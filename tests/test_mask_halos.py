#!/bin/env python
"""
Tests for swiftlet.mask_halos.

Test tests work on one rank, with small fake halo lightcones and SOAP catalogues, and that
write_binary_masks stops, saying why, without MPI or parallel HDF5.

write_binary_masks writes hdf5 files with masks using parallel HDF5 (driver="mpio"). The masks are checked to see if
they are written correctly or the same way on one rank.
"""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pytest
import unyt

HAVE_MPI_EXTRA = all(importlib.util.find_spec(name) is not None for name in ("mpi4py", "virgo"))
needs_mpi = pytest.mark.skipif(not HAVE_MPI_EXTRA, reason="needs mpi4py and virgodc")

h5py = pytest.importorskip("h5py")
hp = pytest.importorskip("healpy")

from swiftlet.flamingo_lightcones import flamingo_shell_redshift_box
from swiftlet.simulation_suites import OUTPUT_LIST_NAME, Simulation, write_output_list

BOX_RES = "L1000N0900"
SIM_NAME = "MASK_TEST"
HALO_FORMAT = "hbt_lightcone_halos/lightcone{lightcone_nr}/lightcone_halos_{snap_nr:04d}.hdf5"
SOAP_FORMAT = "SOAP-HBT/halo_properties_{snap_nr:04d}.hdf5"
OUTPUT_REDSHIFTS = np.array([0.30, 0.25, 0.20, 0.15, 0.10, 0.05, 0.0])  # snapshots 0 - 6
SHELLS = np.array([[0.0, 0.05], [0.05, 0.10]])
NSIDE = 16
MPC_CM = 3.08567758e24
MSUN_G = unyt.unyt_quantity(1.0, "Msun").to_value("g")
SCALE_RADIUS = [1.0, 2.0]
LOG_MASS_BINS = ((12.0, 16.0), 1.0)  # bins 12-13, 13-14, 14-15 and 15-16

# the haloes of the fake lightcone: (snapshot, direction, comoving distance [Mpc], redshift, R500c [comoving Mpc],
# M500c [Msun], central).
# Distances and redshifts needn't agree as only the redshifts select the shell
HALOS = [
    (6, (1.0, 0.0, 0.0), 100.0, 0.02, 3.0, 10**12.5, 1),  # shell 0
    (6, (0.0, 1.0, 1.0), 120.0, 0.03, 4.0, 10**14.5, 1),  # shell 0
    (5, (0.0, 0.0, -1.0), 150.0, 0.045, 5.0, 10**14.2, 1),  # shell 0, from the next snapshot
    (6, (-1.0, 0.0, 0.0), 100.0, 0.01, 6.0, 10**14.5, 0),  # shell 0, not central: left out with SO properties
    (5, (0.0, -1.0, 0.0), 200.0, 0.07, 6.0, 10**13.5, 1),  # shell 1
    (4, (1.0, 1.0, 0.0), 300.0, 0.09, 8.0, 10**15.5, 1),  # shell 1
]


def set_units(dataset, length, mass, a_exponent, cgs):
    """Give a dataset the unit attributes of a SOAP catalogue."""
    for symbol, exponent in (("I", 0), ("L", length), ("M", mass), ("T", 0), ("t", 0)):
        dataset.attrs[f"U_{symbol} exponent"] = [float(exponent)]
    dataset.attrs["a-scale exponent"] = [float(a_exponent)]
    dataset.attrs["h-scale exponent"] = [0.0]
    dataset.attrs["Conversion factor to CGS (not including cosmological corrections)"] = [cgs]


@pytest.fixture(scope="module")
def simulation_dir(tmp_path_factory):
    """
    Write a fake simulation's output list, SOAP catalogues and halo lightcone 0, in a FLAMINGO-like layout.

    Returns its directory.
    """
    directory = tmp_path_factory.mktemp("runs") / BOX_RES / SIM_NAME
    directory.mkdir(parents=True)
    write_output_list(directory / OUTPUT_LIST_NAME, OUTPUT_REDSHIFTS)

    for snap_nr, redshift in enumerate(OUTPUT_REDSHIFTS):
        in_snap = [halo for halo in HALOS if halo[0] == snap_nr]
        # SOAP: a halo at every other row, so the lightcone's SOAPIndex has to be followed
        nr_rows = 2 * len(in_snap) + 1
        radius, mass = np.full(nr_rows, 0.5), np.full(nr_rows, 1.0)
        for i, (_, _, _, _, r500, m500, _) in enumerate(in_snap):
            radius[2 * i + 1], mass[2 * i + 1] = r500, m500 / 1e10
        soap = directory / SOAP_FORMAT.format(snap_nr=snap_nr)
        soap.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(soap, "w") as f:
            f.create_group("SWIFT/Header").attrs["Scale-factor"] = [1.0 / (1.0 + redshift)]
            set_units(f.create_dataset("SO/500_crit/SORadius", data=radius), 1, 0, 1, MPC_CM)
            set_units(f.create_dataset("SO/500_crit/TotalMass", data=mass), 0, 1, 0, 1e10 * MSUN_G)

        lightcone = directory / HALO_FORMAT.format(lightcone_nr=0, snap_nr=snap_nr)
        lightcone.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(lightcone, "w") as f:
            centres = [np.array(d) / np.linalg.norm(d) * r for _, d, r, _, _, _, _ in in_snap]
            f["Lightcone/HaloCentre"] = np.reshape(centres, (len(in_snap), 3))
            f["Lightcone/Redshift"] = np.array([h[3] for h in in_snap], dtype=float)
            f["Lightcone/SnapshotNumber"] = np.full(len(in_snap), snap_nr, dtype=np.int64)
            f["InputHalos/IsCentral"] = np.array([h[6] for h in in_snap], dtype=np.int64)
            f["InputHalos/SOAPIndex"] = 2 * np.arange(len(in_snap), dtype=np.int64) + 1
    return directory


@pytest.fixture
def world():
    """MPI.COMM_WORLD, of one rank."""
    if not HAVE_MPI_EXTRA:
        pytest.skip("needs mpi4py and virgodc")
    from mpi4py import MPI

    if MPI.COMM_WORLD.Get_size() != 1:
        pytest.skip("runs on one rank")
    return MPI.COMM_WORLD


@pytest.fixture
def mask_halos(world, monkeypatch):
    """
    swiftlet.mask_halos, write with h5py's default driver if h5py has no parallel HDF5 (one rank only).

    Returns the module.
    """
    import swiftlet.mask_halos as module

    if not h5py.get_config().mpi:
        original = h5py.File

        def serial_file(name, mode="r", driver=None, comm=None, **kwargs):
            return original(name, mode, **kwargs)

        monkeypatch.setattr(module.h5py, "File", serial_file)
        monkeypatch.setattr(module.h5py, "get_config", lambda: SimpleNamespace(mpi=True))
        monkeypatch.setattr(h5py.Dataset, "collective", property(lambda self: nullcontext()), raising=False)
    return module


def expected_mask(halos, radius_coef, mass_bin, rotation=None):
    """
    The expected mask of the haloes in a mass bin, drawn with healpy: 0 within radius_coef * R500c of a halo, 1
    elsewhere.
    """
    mask = np.ones(hp.nside2npix(NSIDE), dtype=np.int32)
    for _, direction, distance, _, r500, m500, _ in halos:
        if not (10 ** mass_bin[0] < m500 <= 10 ** mass_bin[1]):
            continue
        vector = np.array(direction, dtype=float) / np.linalg.norm(direction)
        if rotation is not None:
            vector = np.array(rotation(*vector))
        mask[hp.query_disc(NSIDE, vector, np.arctan(radius_coef * r500 / distance))] = 0
    return mask


def write_masks(
    mask_halos, simulation_dir, tmp_path, latitudes, longitudes, bin_method="both", absolute=False, shells=SHELLS
):
    """Write the masks of lightcone 0 for the shells given and return the names of the files written."""
    halo_format = str(simulation_dir / HALO_FORMAT) if absolute else HALO_FORMAT
    tmp_path.mkdir(parents=True, exist_ok=True)
    shell_file = tmp_path / "shell_redshifts.txt"
    np.savetxt(shell_file, shells, delimiter=",")

    mask_halos.write_binary_masks(
        Simulation.from_path(str(simulation_dir)),
        halo_format,
        "SO/500_crit/TotalMass",
        "SO/500_crit/SORadius",
        nshell=len(shells),
        nside=NSIDE,
        latitudes=latitudes,
        longitudes=longitudes,
        lightcone_numbers=[0],
        mask_filename="masks.hdf5",
        output_dir=str(tmp_path),
        comm=sys.modules["mpi4py.MPI"].COMM_WORLD,
        bin_method=bin_method,
        log_mass_bin_range=LOG_MASS_BINS[0],
        log_mass_bin_width=LOG_MASS_BINS[1],
        scale_radius=SCALE_RADIUS,
        shell_redshift_file=str(shell_file),
    )
    return {method: tmp_path / f"lightcone0.{method}_masks.hdf5" for method in ("discrete", "cumulative")}


@pytest.mark.parametrize("absolute", [False, True], ids=["halo lightcones in the simulation", "absolute path"])
def test_masks_of_each_shell(mask_halos, simulation_dir, tmp_path, absolute):
    """Test that each mask is exactly the apertures of the central haloes."""
    no_rotation = np.zeros(len(SHELLS))
    files = write_masks(mask_halos, simulation_dir, tmp_path, no_rotation, no_rotation, absolute=absolute)

    for method, filename in files.items():
        with h5py.File(filename, "r") as f:
            np.testing.assert_array_equal(f["metadata"].attrs["redshift_range"], SHELLS)
            mass_bins = f["metadata"].attrs["log_mass_bins"]
            if method == "discrete":
                np.testing.assert_array_equal(mass_bins, [[12, 13], [13, 14], [14, 15], [15, 16]])
            else:
                np.testing.assert_array_equal(mass_bins, [[12, 16], [13, 16], [14, 16], [15, 16]])

            for shell_nr, (z_min, z_max) in enumerate(SHELLS):
                kept = [h for h in HALOS if z_min <= h[3] <= z_max and h[6] == 1]
                for ri, coef in enumerate(SCALE_RADIUS):
                    for mj, mass_bin in enumerate(mass_bins):
                        mask = f["mask"][f"R{ri}_M{mj}"][shell_nr]
                        np.testing.assert_array_equal(mask, expected_mask(kept, coef, mass_bin), (method, shell_nr))
            # the masks hide something, and are one byte per pixel
            assert np.any(f["mask"]["R1_M2"][0] == 0)
            assert all(f["mask"][name].dtype == np.uint8 for name in f["mask"])


def test_each_soap_catalogue_read_once(mask_halos, simulation_dir, tmp_path, monkeypatch):
    """
    Test that a snapshot shared by neighbouring shells has its SOAP catalogue read once, and the masks are the same as
    reading it for each shell.
    """
    reads = []
    original = mask_halos.read_soap_radius_and_mass

    def counted(soap_fn, *args, **kwargs):
        reads.append(soap_fn)
        return original(soap_fn, *args, **kwargs)

    monkeypatch.setattr(mask_halos, "read_soap_radius_and_mass", counted)
    no_rotation = np.zeros(len(SHELLS))
    files = write_masks(mask_halos, simulation_dir, tmp_path / "cached", no_rotation, no_rotation, "discrete")
    assert len(reads) == len(set(reads))
    assert any("_0005" in name for name in reads)

    # the same masks as without keeping the catalogues between shells
    monkeypatch.setattr(mask_halos, "read_shell_halo_properties", uncached(mask_halos.read_shell_halo_properties))
    again = write_masks(mask_halos, simulation_dir, tmp_path / "uncached", no_rotation, no_rotation, "discrete")
    assert len(reads) > len(set(reads))
    with h5py.File(files["discrete"], "r") as mine, h5py.File(again["discrete"], "r") as theirs:
        for name in mine["mask"]:
            np.testing.assert_array_equal(mine["mask"][name][...], theirs["mask"][name][...])


def uncached(read_shell_halo_properties):
    """read_shell_halo_properties keeping no SOAP catalogue between shells."""

    def read(*args, soap_cache=None, **kwargs):
        return read_shell_halo_properties(*args, soap_cache={}, **kwargs)

    return read


def test_shells_with_no_haloes_kept(mask_halos, simulation_dir, tmp_path):
    """
    Test that a shell where no halo is kept, whether its only halo isn't central or it has no haloes at all, has masks
    of all ones, and the shell before it is masked as usual.
    """
    shells = np.array([[0.0, 0.05], [0.005, 0.015], [0.2, 0.3]])
    assert [h[6] for h in HALOS if 0.005 <= h[3] <= 0.015] == [0]  # one halo, not central
    assert not [h for h in HALOS if 0.2 <= h[3] <= 0.3]
    no_rotation = np.zeros(len(shells))
    files = write_masks(mask_halos, simulation_dir, tmp_path, no_rotation, no_rotation, "discrete", shells=shells)

    with h5py.File(files["discrete"], "r") as f:
        np.testing.assert_array_equal(f["metadata"].attrs["redshift_range"], shells)
        for name in f["mask"]:
            masks = f["mask"][name][...]
            np.testing.assert_array_equal(masks[1:], 1, name)

        kept = [h for h in HALOS if 0.0 <= h[3] <= 0.05 and h[6] == 1]
        expected = expected_mask(kept, SCALE_RADIUS[1], f["metadata"].attrs["log_mass_bins"][2])
        np.testing.assert_array_equal(f["mask"]["R1_M2"][0], expected)

        assert np.any(expected == 0)


@pytest.fixture
def broken_simulation_dir(simulation_dir, tmp_path):
    """Make a copy of the fake simulation that will be broken."""
    copy = tmp_path / "runs" / BOX_RES / SIM_NAME
    shutil.copytree(simulation_dir, copy)
    return copy


def test_halo_missing_from_its_soap_catalogue(mask_halos, broken_simulation_dir, tmp_path):
    """Test that a file pointing a halo to not in a SOAP catalogue fails."""
    with h5py.File(broken_simulation_dir / HALO_FORMAT.format(lightcone_nr=0, snap_nr=6), "r+") as f:
        f["InputHalos/SOAPIndex"][1] = -1
    no_rotation = np.zeros(len(SHELLS))
    with pytest.raises(ValueError, match="1 haloes of snapshot 6 in the halo lightcone files have no row in its SOAP"):
        write_masks(mask_halos, broken_simulation_dir, tmp_path / "masks", no_rotation, no_rotation, "discrete")


@needs_mpi
def test_rotation_of_all_haloes_at_once():
    """rotate_cluster_coords rotates every halo as healpy's Rotator rotates its direction, keeping its distance."""
    import swiftlet.mask_halos as mask_halos

    rng = np.random.default_rng(5)
    coords = rng.normal(0, 300, (50, 3))
    coords[7] = 0.0  # a halo at the observer stays there
    rotator = hp.Rotator(rot=[30.0, 75.0], inv=True, deg=True)
    rotated = mask_halos.rotate_cluster_coords(coords, rotator)

    distances = np.linalg.norm(coords, axis=1)
    for i in range(len(coords)):
        if distances[i] == 0:
            np.testing.assert_array_equal(rotated[i], coords[i])
        else:
            np.testing.assert_allclose(rotated[i], np.array(rotator(*(coords[i] / distances[i]))) * distances[i])
    np.testing.assert_allclose(np.linalg.norm(rotated, axis=1), distances)


def test_rotation_angles_without_units(mask_halos, simulation_dir, tmp_path):
    """
    Test the rotation angles given as plain numbers are degrees give the same masks as with units and a shell's haloes
    are rotated as its map is.
    """
    latitudes = np.array([0.0, 30.0])
    longitudes = np.array([0.0, 75.0])
    plain = write_masks(mask_halos, simulation_dir, tmp_path / "plain", latitudes, longitudes, "discrete")
    radians = write_masks(
        mask_halos,
        simulation_dir,
        tmp_path / "radians",
        np.deg2rad(latitudes) * unyt.rad,
        np.deg2rad(longitudes) * unyt.rad,
        "discrete",
    )

    rotation = hp.Rotator(rot=[30.0, 75.0], inv=True, deg=True)
    kept = [h for h in HALOS if SHELLS[1, 0] <= h[3] <= SHELLS[1, 1] and h[6] == 1]
    with h5py.File(plain["discrete"], "r") as mine, h5py.File(radians["discrete"], "r") as theirs:
        for name in mine["mask"]:
            np.testing.assert_array_equal(mine["mask"][name][...], theirs["mask"][name][...])
        mass_bins = mine["metadata"].attrs["log_mass_bins"]
        for ri, coef in enumerate(SCALE_RADIUS):
            for mj, mass_bin in enumerate(mass_bins):
                expected = expected_mask(kept, coef, mass_bin, rotation)
                np.testing.assert_array_equal(mine["mask"][f"R{ri}_M{mj}"][1], expected)


@needs_mpi
@pytest.mark.skipif(not h5py.get_config().mpi, reason="needs h5py built with parallel HDF5")
def test_masks_on_several_ranks(simulation_dir, tmp_path):
    """
    On 3 ranks, test that each mask is the same as drawn with healpy.

    The haloes need to be passed to the ranks whose pixels their apertures reach with each rank writing its own pixels
    of the same file.
    """
    mpiexec = Path(sys.executable).parent / "mpiexec"
    mpiexec = str(mpiexec) if mpiexec.is_file() else shutil.which("mpiexec")
    if mpiexec is None:
        pytest.skip("mpiexec is not available")

    shell_file = tmp_path / "shell_redshifts.txt"
    np.savetxt(shell_file, SHELLS, delimiter=",")
    latitudes, longitudes = [0.0, 30.0], [0.0, 75.0]
    args = dict(
        simulation_dir=str(simulation_dir),
        halo_format=HALO_FORMAT,
        nshell=len(SHELLS),
        nside=NSIDE,
        latitudes=latitudes,
        longitudes=longitudes,
        output_dir=str(tmp_path),
        log_mass_bin_range=LOG_MASS_BINS[0],
        log_mass_bin_width=LOG_MASS_BINS[1],
        scale_radius=SCALE_RADIUS,
        shell_redshift_file=str(shell_file),
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([str(Path(__file__).resolve().parents[1]), env.get("PYTHONPATH", "")])
    run = subprocess.run(
        [mpiexec, "-n", "3", sys.executable, str(Path(__file__).parent / "mpi_mask_halos.py"), json.dumps(args)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]

    rotations = [None, hp.Rotator(rot=[latitudes[1], longitudes[1]], inv=True, deg=True)]
    for method in ("discrete", "cumulative"):
        with h5py.File(tmp_path / f"lightcone0.{method}_masks.hdf5", "r") as f:
            mass_bins = f["metadata"].attrs["log_mass_bins"]
            for shell_nr, (z_min, z_max) in enumerate(SHELLS):
                kept = [h for h in HALOS if z_min <= h[3] <= z_max and h[6] == 1]
                for ri, coef in enumerate(SCALE_RADIUS):
                    for mj, mass_bin in enumerate(mass_bins):
                        expected = expected_mask(kept, coef, mass_bin, rotations[shell_nr])
                        np.testing.assert_array_equal(f["mask"][f"R{ri}_M{mj}"][shell_nr], expected)


def test_shells_of_the_box_size(tmp_path):
    """Check the shell redshift file of a FLAMINGO simulation is the one of its box size."""
    assert flamingo_shell_redshift_box("/data/flamingo/L1000N1800/HYDRO_FIDUCIAL/lightcone0/halos_0077.hdf5") == "L1"
    assert flamingo_shell_redshift_box("L1000N0900") == "L1"
    assert flamingo_shell_redshift_box("/data/flamingo/L2800N5040/HYDRO_FIDUCIAL/x.hdf5") == "L2p8"
    with pytest.raises(ValueError, match="no FLAMINGO shell redshift file"):
        flamingo_shell_redshift_box("/data/L5000N1000/RUN/x.hdf5")


def write_with(mask_halos, simulation, comm, output_dir, shell_file=None):
    """Call write_binary_masks for 2 shells of lightcone 0 with the simulation and comm given."""
    mask_halos.write_binary_masks(
        simulation,
        HALO_FORMAT,
        "SO/500_crit/TotalMass",
        "SO/500_crit/SORadius",
        nshell=2,
        nside=NSIDE,
        latitudes=np.zeros(2),
        longitudes=np.zeros(2),
        lightcone_numbers=[0],
        mask_filename="masks.hdf5",
        output_dir=str(output_dir),
        comm=comm,
        shell_redshift_file=shell_file,
    )


def test_refused_inputs(mask_halos, world, simulation_dir, tmp_path):
    """
    Check write_binary_masks reads a Simulation on disk.
    """
    one_shell = tmp_path / "one_shell.txt"
    np.savetxt(one_shell, SHELLS[:1], delimiter=",")
    simulation = Simulation.from_path(str(simulation_dir))

    with pytest.raises(TypeError, match="takes a swiftlet.Simulation, not str"):
        write_with(mask_halos, str(simulation_dir / SOAP_FORMAT), world, tmp_path)
    with pytest.raises(ValueError, match="not remotely"):
        write_with(
            mask_halos, simulation.with_paths(directory=f"{BOX_RES}/{SIM_NAME}", remote=object()), world, tmp_path
        )
    with pytest.raises(ValueError, match="only 1 shells"):
        write_with(mask_halos, simulation, world, tmp_path, str(one_shell))


@needs_mpi
def test_refused_without_parallel_hdf5(world, simulation_dir, tmp_path, monkeypatch):
    """Check that without h5py built with parallel HDF5  write_binary_masks stops before reading or writing anything."""
    import swiftlet.mask_halos as mask_halos

    monkeypatch.setattr(mask_halos.h5py, "get_config", lambda: SimpleNamespace(mpi=False))
    output_dir = tmp_path / "masks"
    with pytest.raises(RuntimeError, match="parallel HDF5"):
        write_with(mask_halos, Simulation.from_path(str(simulation_dir)), world, output_dir)
    assert not output_dir.exists()


@needs_mpi
@pytest.mark.parametrize("comm", [None, "COMM_WORLD"], ids=["None", "a name"])
def test_refused_without_a_communicator(simulation_dir, tmp_path, comm):
    """Check if write_binary_masks needs an MPI communicator."""
    import swiftlet.mask_halos as mask_halos

    with pytest.raises(TypeError, match="needs an MPI communicator"):
        write_with(mask_halos, Simulation.from_path(str(simulation_dir)), comm, tmp_path)


def test_refused_without_mpi4py(simulation_dir, tmp_path, monkeypatch):
    """
    Test that the module imports without MPI (no mpi4py or virgodc) and write_binary_masks stops if called.
    """
    for name in ("mpi4py", "mpi4py.MPI", "virgo", "virgo.mpi", "virgo.mpi.parallel_hdf5", "virgo.mpi.parallel_sort"):
        monkeypatch.setitem(sys.modules, name, None)
    import swiftlet.mask_halos as mask_halos

    with pytest.raises(ImportError, match=r"swiftlet-lightcones\[mpi\]"):
        write_with(mask_halos, Simulation.from_path(str(simulation_dir)), None, tmp_path)


def test_imports_without_mpi():
    """Sanity check that importing swiftlet.mask_halos, in a new interpreter, imports neither mpi4py nor virgo."""
    code = "import sys, swiftlet.mask_halos; print(sorted(n for n in ('mpi4py', 'virgo') if n in sys.modules))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"
