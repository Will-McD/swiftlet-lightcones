#!/bin/env python
"""
Tests of healpix_map_utils.write_rotated_lightcone_chunks.

The shells are small fake lightcone_io HEALPix map files written to a temporary directory, and the expected maps are
worked out with healpy directly.
"""

import numpy as np
import pytest
import unyt

h5py = pytest.importorskip("h5py")
hp = pytest.importorskip("healpy")
pytest.importorskip("lightcone_io")
healpix_map_utils = pytest.importorskip("swiftlet.healpix_map_utils")

BASENAME = "lightcone0"
NSIDE = 32
MAPS = ("TotalMass", "ComptonY")  # summed (power -2) and averaged (power 0) when downsampled
POWER = {"TotalMass": -2, "ComptonY": 0}

# the rotation of each shell
THETA = np.array([10.0, 10.0, 40.0, 40.0, 0.0, 10.0])
PHI = np.array([20.0, 20.0, 20.0, 20.0, 0.0, 20.0])

# redshift boundaries of fake lightcone dataset
REDSHIFTS = np.array([[0.1 * i, 0.1 * (i + 1)] for i in range(len(THETA))])
CHUNKS = [(0, 2), (2, 4), (4, 5), (5, 6)]


def write_shells(basedir, nside=NSIDE, nr_shells=len(THETA)):
    """
    Write fake lightcone_io shells, one file each, with the maps of MAPS.

    Returns {shell number: {map name: values}}.
    """
    rng = np.random.default_rng(7)
    values = {}
    for shell_nr in range(nr_shells):
        filename = basedir / f"{BASENAME}_shells" / f"shell_{shell_nr}" / f"{BASENAME}.shell_{shell_nr}.0.hdf5"
        filename.parent.mkdir(parents=True, exist_ok=True)
        values[shell_nr] = {}
        with h5py.File(filename, "w") as f:
            shell = f.create_group("Shell")
            shell.attrs["nr_files_per_shell"] = [1]
            shell.attrs["comoving_inner_radius"] = [100.0 * shell_nr]
            shell.attrs["comoving_outer_radius"] = [100.0 * (shell_nr + 1)]
            f.create_group("Units").attrs["Unit length in cgs (U_L)"] = [3.08567758e24]
            for name in MAPS:
                # smooth maps with structure on large scales, so the rotations are accurate at this nside
                data = hp.alm2map(hp.synalm(1.0 / (1 + np.arange(2 * nside)) ** 2, lmax=2 * nside - 1), nside) + 5
                data = data.astype(np.float32)
                dataset = f.create_dataset(name, data=data, chunks=(1024,), compression="gzip")
                dataset.attrs["nside"] = [nside]
                dataset.attrs["number_of_pixels"] = [len(data)]
                for exponent in ("U_I", "U_L", "U_M", "U_T", "U_t"):
                    dataset.attrs[f"{exponent} exponent"] = [0.0]
                dataset.attrs["Conversion factor to CGS (not including cosmological corrections)"] = [1.0]
                values[shell_nr][name] = data
    return values


@pytest.fixture(params=["lightcone_io", "formatted_path"])
def source(request):
    """How the shells are given: lightcone_io's basedir and basename, or a formatted path to each shell's file."""
    return request.param


@pytest.fixture
def shells(tmp_path, monkeypatch):
    """
    Fake shells in a FLAMINGO L1 sim, and the shell redshift file.

    Without healpy pixel weights the rotations are done with rotate_map, as healpy's rotate_map_alms.
    """
    basedir = tmp_path / "L1000N0900" / "HYDRO_FIDUCIAL" / "healpix_maps"
    values = write_shells(basedir)
    redshift_file = tmp_path / "shell_redshifts_z.txt"
    np.savetxt(redshift_file, REDSHIFTS, delimiter=",")
    boxes = []
    monkeypatch.setattr(
        healpix_map_utils, "flamingo_shell_redshift_file", lambda box: boxes.append(box) or str(redshift_file)
    )
    monkeypatch.setattr(healpix_map_utils, "healpy_pixel_weights_available", lambda **kwargs: False)
    return basedir, values, boxes


def expected_chunk(values, name, first, stop, rotate_nside, output_nside, shift=0):
    r"""The expected map for a chunk from summing shells at rotate_nside and rotated with healpy at output_nside."""
    chunk_map = np.zeros(hp.nside2npix(rotate_nside))
    for shell_nr in range(first + shift, stop + shift):
        data = values[shell_nr][name].astype(np.float64)
        if rotate_nside != NSIDE:
            data = hp.ud_grade(data, nside_out=rotate_nside, power=POWER[name])
        chunk_map += data
    theta, phi = THETA[first + shift], PHI[first + shift]

    if theta != 0 or phi != 0:
        chunk_map = hp.Rotator(rot=[theta, phi], inv=True, deg=True).rotate_map_alms(chunk_map, use_pixel_weights=False)

    if rotate_nside != output_nside:
        chunk_map = hp.ud_grade(chunk_map, nside_out=output_nside, power=POWER[name])
    return chunk_map


def formatted_path(basedir, field="file_nr"):
    """The formatted path of the fake shells' files, as sum_maps takes."""
    return f"{basedir}/{BASENAME}_shells/shell_{{{field}}}/{BASENAME}.shell_{{{field}}}.0.hdf5"


def write(basedir, tmp_path, source="lightcone_io", **kwargs):
    """Run write_rotated_lightcone_chunks on the fake shells and return the output file."""
    arguments = dict(
        map_names=list(MAPS),
        theta_arr_deg=THETA,
        phi_arr_deg=PHI,
        output_filename=str(tmp_path / "rotated.hdf5"),
        output_nside=NSIDE,
    )
    arguments.update(kwargs)
    if source == "lightcone_io":
        healpix_map_utils.write_rotated_lightcone_chunks(str(basedir), BASENAME, **arguments)
    else:
        healpix_map_utils.write_rotated_lightcone_chunks(formatted_path(basedir), None, **arguments)
    return arguments["output_filename"]


def test_rotation_groups():
    """Test that chunks are runs of neighbouring shells with the same pair of angles, not shells sharing one angle."""
    assert healpix_map_utils._rotation_groups(THETA, PHI) == CHUNKS
    assert healpix_map_utils._rotation_groups([0, 0, 0], [0, 0, 0]) == [(0, 3)]
    assert healpix_map_utils._rotation_groups([5, 6, 5], [1, 1, 1]) == [(0, 1), (1, 2), (2, 3)]
    assert healpix_map_utils._rotation_groups([], []) == []


@pytest.mark.parametrize("rotate_nside, output_nside", [(None, NSIDE), (NSIDE, 16), (16, 16)])
def test_totals_match_healpy(shells, tmp_path, source, rotate_nside, output_nside):
    """
    Check every shell is read from lightcone_io's shells or a formatted path, each
    chunk of shells with the same angles is summed and rotated, the first one included, at the maps' own nside unless
    rotate_nside is given, and the total of the chunks is written for each map, with the chunks' angles, shells and
    redshifts as metadata.
    """
    basedir, values, boxes = shells
    outfile = write(basedir, tmp_path, source, rotate_nside=rotate_nside, output_nside=output_nside)
    rotate_at = NSIDE if rotate_nside is None else rotate_nside
    with h5py.File(outfile, "r") as f:
        for name in MAPS:
            expected = sum(expected_chunk(values, name, a, b, rotate_at, output_nside) for a, b in CHUNKS)
            assert f[name].dtype == np.float64 and len(f[name]) == hp.nside2npix(output_nside)
            np.testing.assert_allclose(f[name][...], expected, rtol=1e-10)

        metadata = f["metadata"].attrs
        np.testing.assert_array_equal(metadata["angles"], [[THETA[a], PHI[a]] for a, _ in CHUNKS])
        np.testing.assert_array_equal(metadata["shell_numbers"], np.arange(len(THETA)))
        np.testing.assert_allclose(metadata["redshift"], REDSHIFTS)

        assert metadata["nside"][0] == output_nside and metadata["nside_rotate"][0] == rotate_at

    assert boxes == ["L1"]  # the redshift file of the box size in basedir


def test_shell_range_and_save_chunks(shells, tmp_path, source):
    """
    Test a shell range sums those shells only and with save_chunks each rotated chunk is written too, with its own
    redshift range and shell numbers.
    """
    basedir, values, _ = shells
    outfile = write(basedir, tmp_path, source, shell_range=(1, 4), save_chunks=True)
    chunks = [(0, 1), (1, 3), (3, 4)]  # shells 1, 2-3 and 4
    with h5py.File(outfile, "r") as f:
        assert sorted(name for name in f if name.startswith("chunk_")) == ["chunk_0", "chunk_1", "chunk_2"]

        for name in MAPS:
            rotated = [expected_chunk(values, name, a, b, NSIDE, NSIDE, shift=1) for a, b in chunks]
            np.testing.assert_allclose(f[name][...], sum(rotated), rtol=1e-10)

            for chunk_nr, (a, b) in enumerate(chunks):
                chunk = f[f"chunk_{chunk_nr}"]
                np.testing.assert_allclose(chunk[name][...], rotated[chunk_nr], rtol=1e-10)
                np.testing.assert_allclose(chunk.attrs["redshift_range"], (REDSHIFTS[a + 1, 0], REDSHIFTS[b, 1]))
                np.testing.assert_array_equal(chunk.attrs["shell_numbers"], np.arange(a + 1, b + 1))
        np.testing.assert_array_equal(f["metadata"].attrs["shell_numbers"], [1, 2, 3, 4])


def test_compression(shells, tmp_path):
    """Check the maps are written with correct compression set by hdf5_dset_kwargs."""
    basedir, _, _ = shells
    with h5py.File(write(basedir, tmp_path, save_chunks=True), "r") as f:
        for dataset in (f["TotalMass"], f["chunk_0/TotalMass"]):
            assert (dataset.compression, dataset.compression_opts, dataset.shuffle) == ("gzip", 4, True)
    with h5py.File(write(basedir, tmp_path, hdf5_dset_kwargs=None), "r") as f:
        assert f["TotalMass"].compression is None
    with h5py.File(write(basedir, tmp_path, hdf5_dset_kwargs={"compression": "lzf"}), "r") as f:
        assert f["TotalMass"].compression == "lzf"


def test_redshift_file_and_unit_conversion(shells, tmp_path):
    """
    Check a shell redshift file must be given when basedir has no FLAMINGO box size and that unit_conversion_func is
    applied to each shell's map before summing.
    """
    basedir, values, boxes = shells
    redshift_file = tmp_path / "other_redshifts.txt"
    np.savetxt(redshift_file, REDSHIFTS + 1, delimiter=",")
    outfile = write(basedir, tmp_path, shell_redshift_file=str(redshift_file), unit_conversion_func=lambda m: 2 * m)
    with h5py.File(outfile, "r") as f:
        np.testing.assert_allclose(f["metadata"].attrs["redshift"], REDSHIFTS + 1)
        for name in MAPS:
            expected = sum(expected_chunk(values, name, a, b, NSIDE, NSIDE) for a, b in CHUNKS)
            np.testing.assert_allclose(f[name][...], 2 * expected, rtol=1e-10)
    assert boxes == []

    other = tmp_path / "maps"
    write_shells(other)
    with pytest.raises(ValueError, match="box/resolution label"):
        write(other, tmp_path)
    (tmp_path / "rotated.hdf5").unlink()
    with pytest.raises(ValueError, match="Nothing not found in shell 0"):
        write(basedir, tmp_path, map_names=["TotalMass", "Nothing"])
    assert not (tmp_path / "rotated.hdf5").exists()  # refused before anything is written


def test_rotate_map_fast_with_pixel_weights(shells, tmp_path, monkeypatch):
    """
    Check that rotate_map_fast is used when pixel weights is given and a chunk with no rotation is returned as it is.
    """
    basedir, values, _ = shells
    calls = []
    rotate_map_fast = healpix_map_utils.rotate_map_fast

    def recorded(base_map, theta, phi, nside, ell_max=None, map_rotator_object=None, map2alm_iter=3):
        calls.append((float(theta.to_value("degree")), float(phi.to_value("degree")), map2alm_iter))
        if theta == 0.0 and phi == 0.0:
            return rotate_map_fast(base_map, theta, phi, nside)
        return hp.Rotator(rot=[float(theta), float(phi)], inv=True, deg=True).rotate_map_alms(
            base_map, use_pixel_weights=False
        ), None

    monkeypatch.setattr(healpix_map_utils, "healpy_pixel_weights_available", lambda **kwargs: True)
    monkeypatch.setattr(healpix_map_utils, "rotate_map_fast", recorded)

    outfile = write(basedir, tmp_path, map_names=["TotalMass"], map2alm_iter=1)
    assert calls == [(THETA[a], PHI[a], 1) for a, _ in CHUNKS]

    with h5py.File(outfile, "r") as f:
        expected = sum(expected_chunk(values, "TotalMass", a, b, NSIDE, NSIDE) for a, b in CHUNKS)
        np.testing.assert_allclose(f["TotalMass"][...], expected, rtol=1e-10)


def test_formatted_paths(shells, tmp_path):
    """
    Check that a formatted path may use {shell_nr} and if without this field it is refused, then the shells found are
    those numbered from 0 until one is missing.
    """
    basedir, values, _ = shells
    outfile = str(tmp_path / "shell_nr.hdf5")
    healpix_map_utils.write_rotated_lightcone_chunks(
        formatted_path(basedir, "shell_nr"), None, list(MAPS), THETA, PHI, outfile, NSIDE
    )
    with h5py.File(outfile, "r") as f, h5py.File(write(basedir, tmp_path), "r") as reference:
        for name in MAPS:
            np.testing.assert_array_equal(f[name][...], reference[name][...])
        assert f["metadata"].attrs["lightcone"][0] == formatted_path(basedir, "shell_nr")

    with pytest.raises(ValueError, match="formatted path with a {file_nr}"):
        healpix_map_utils.write_rotated_lightcone_chunks(str(basedir), None, list(MAPS), THETA, PHI, outfile, NSIDE)
    with pytest.raises(FileNotFoundError, match="no file for shell 6"):
        write(
            basedir, tmp_path, "formatted_path", shell_range=(4, 6), theta_arr_deg=np.zeros(7), phi_arr_deg=np.zeros(7)
        )


def test_nside_read_from_the_maps(tmp_path, monkeypatch):
    """
    Check the maps' nside is read from the first shell and that rotation occurs at this nside unless specified by
    rotate_nside is given.
    """
    basedir = tmp_path / "L1000N0900" / "maps"
    values = write_shells(basedir, nside=16)
    redshift_file = tmp_path / "redshifts.txt"
    np.savetxt(redshift_file, REDSHIFTS, delimiter=",")
    monkeypatch.setattr(healpix_map_utils, "healpy_pixel_weights_available", lambda **kwargs: False)
    outfile = write(basedir, tmp_path, output_nside=16, shell_redshift_file=str(redshift_file))
    with h5py.File(outfile, "r") as f:
        assert f["metadata"].attrs["nside_rotate"][0] == 16

        for name in MAPS:
            expected = 0

            for first, stop in CHUNKS:
                chunk_map = sum(values[nr][name].astype(np.float64) for nr in range(first, stop))
                if THETA[first] != 0 or PHI[first] != 0:
                    chunk_map = hp.Rotator(rot=[THETA[first], PHI[first]], inv=True, deg=True).rotate_map_alms(
                        chunk_map, use_pixel_weights=False
                    )
                expected = expected + chunk_map
            np.testing.assert_allclose(f[name][...], expected, rtol=1e-10)


def test_no_pixel_weight_downloads(shells, tmp_path, monkeypatch):
    """
    Without installed pixel weights, test that the rotations never ask healpy to download them.

    This is for machines without internet access, so each attempt waits for its timeout (up to a minute per rotation)
    before going on without them.
    """
    import healpy.sphtfunc

    downloads = []
    monkeypatch.setattr(healpy.sphtfunc.data, "get_pkg_data_filename", lambda *args, **kwargs: downloads.append(args))
    basedir, values, _ = shells
    healpix_map_utils.rotate_map(values[0]["TotalMass"].astype(np.float64), THETA[0] * unyt.deg, PHI[0] * unyt.deg)
    write(basedir, tmp_path)
    assert downloads == []


def test_downsample_powers_without_mpi(monkeypatch):
    """
    Test that the downsampling powers are read from the healpix_map_utils and not LightconeIo, which requires mpi4py,
    but both sets of values match.
    """
    assert healpix_map_utils.downsample_power_of("TotalMass") == -2
    assert healpix_map_utils.downsample_power_of("ComptonY") == 0
    with pytest.raises(KeyError, match="unknown downsampling power for 'Nothing'"):
        healpix_map_utils.downsample_power_of("Nothing")
    try:
        from lightcone_io.downsample_maps import get_power
    except ImportError:  # no mpi4py: nothing to compare with
        return
    for name, power in healpix_map_utils.DOWNSAMPLE_POWERS.items():
        assert get_power(name) == power, name


def fake_pixel_weights(directory, *nsides):
    """
    Write fake healpy pixel weight files of each nside to directory/full_weights and return the
    directory as a str.
    """
    (directory / "full_weights").mkdir(parents=True)
    for nside in nsides:
        (directory / "full_weights" / f"healpix_full_weights_nside_{nside:04d}.fits").touch()
    return str(directory)


@pytest.fixture
def weight_dirs(tmp_path, monkeypatch):
    """
    The three places pixel weights are looked for, in order: a datapath argument, HEALPY_PIXEL_WEIGHTS and
    <sys.prefix>/share/healpy-data, as directories with no weights yet.
    """
    monkeypatch.setenv("HEALPY_PIXEL_WEIGHTS", str(tmp_path / "env"))
    monkeypatch.setattr(healpix_map_utils.sys, "prefix", str(tmp_path / "venv"))
    return tmp_path / "argument", tmp_path / "env", tmp_path / "venv" / "share" / "healpy-data"


def test_pixel_weights_found_in_order(weight_dirs):
    """
    Check the pixel weights are looked for at the path given, then HEALPY_PIXEL_WEIGHTS, then
    <sys.prefix>/share/healpy-data, and if there are no weights they are reported as missing instead of being
    downloaded.
    """
    argument, env, share = weight_dirs
    assert not healpix_map_utils.healpy_pixel_weights_available()
    assert not healpix_map_utils.healpy_pixel_weights_available(nside=16)
    with pytest.raises(FileNotFoundError, match="no full_weights/ folder"):
        healpix_map_utils.find_healpy_pixel_weights_dir()
    with pytest.raises(FileNotFoundError, match="No healpy pixel weights for nside=16"):
        healpix_map_utils.check_healpy_pixel_weights(16)

    for directory in (share, env, argument):  # each one found before those already there
        fake_pixel_weights(directory, 16)
        assert healpix_map_utils.find_healpy_pixel_weights_dir(str(argument)) == str(directory)
        assert healpix_map_utils.check_healpy_pixel_weights(16, str(argument)) == str(directory)
        assert healpix_map_utils.healpy_pixel_weights_available(nside=16, datapath=str(argument))
    assert not healpix_map_utils.healpy_pixel_weights_available(nside=32, datapath=str(argument))


def test_pixel_weights_of_each_nside_in_any_folder(weight_dirs):
    """
    Check the weights of an nside are found in the next folder if a previous file one holds only other nsides.
    """
    _, env, share = weight_dirs
    fake_pixel_weights(env, 16)
    fake_pixel_weights(share, 32)
    assert healpix_map_utils.find_healpy_pixel_weights_dir() == str(env)
    assert healpix_map_utils.check_healpy_pixel_weights(16) == str(env)
    assert healpix_map_utils.check_healpy_pixel_weights(32) == str(share)
    assert healpix_map_utils.healpy_pixel_weights_available(nside=32)
    assert not healpix_map_utils.healpy_pixel_weights_available(nside=64)


def test_rotate_map_fast_uses_weights_of_the_input_nside(weight_dirs, monkeypatch):
    """
    Check rotate_map_fast reads the pixel weights of the map it is given, not of the nside it outputs at and that the
    map is rotated the same way as healpy does.
    """
    _, env, _ = weight_dirs
    fake_pixel_weights(env, 16)  # only the input map's nside
    map2alm = hp.map2alm
    calls = []

    def spy(base_map, **kwargs):
        calls.append((hp.npix2nside(len(base_map)), kwargs["use_pixel_weights"], kwargs["datapath"]))
        # the stand-in weight files can't be read: rotate without them
        return map2alm(base_map, **{**kwargs, "use_pixel_weights": False, "datapath": None})

    monkeypatch.setattr(healpix_map_utils.hp, "map2alm", spy)
    base_map = np.random.default_rng(3).random(hp.nside2npix(16))
    rotated, _ = healpix_map_utils.rotate_map_fast(base_map, 30.0 * unyt.deg, 60.0 * unyt.deg, 8, ell_max=24)

    assert calls == [(16, True, str(env))]
    rotator = hp.Rotator(rot=[30.0, 60.0], inv=True, deg=True)
    alm = rotator.rotate_alm(map2alm(base_map, lmax=24, iter=3, use_pixel_weights=False), lmax=24)
    np.testing.assert_allclose(rotated, hp.alm2map(alm, nside=8, lmax=24), rtol=1e-10, atol=1e-12)
