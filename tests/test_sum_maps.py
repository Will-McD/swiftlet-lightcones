#!/bin/env python
"""
Tests of healpix_map_utils.sum_maps.

The input files are small fake lightcone shell files written to a temporary directory: maps of several sizes, stored
in HDF5 chunks or in one piece, as floats and whole numbers, with the groups and attributes of lightcone_io maps.
"""

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")
healpix_map_utils = pytest.importorskip("swiftlet.healpix_map_utils")

FILE_NUMBERS = range(4)
# map name: (nside, rows per HDF5 chunk or None for a map in one piece, dtype)
MAPS = {
    "Big": (128, 10_000, np.float32),
    "Small": (16, None, np.float32),
    "Counts": (32, 1_000, np.int64),
    "Double": (64, 4_096, np.float64),
}


def write_input(filename, seed, nside_of=None, units="Msun", maps=MAPS):
    """
    Write a fake input file of maps, compressed with gzip level 9 as lightcone maps can be.

    Returns {map name: values written}.
    """
    rng = np.random.default_rng(seed)
    values = {}
    with h5py.File(filename, "w") as f:
        f.create_group("Units").attrs["Unit length in cgs (U_L)"] = [3.08567758e24]
        f.create_group("Shell").attrs["comoving_inner_radius"] = [100.0 + seed]
        for name, (nside, chunk_rows, dtype) in maps.items():
            nside = (nside_of or {}).get(name, nside)
            npix = 12 * nside**2
            if dtype == np.int64:
                data = rng.integers(0, 10, npix).astype(dtype)
            else:
                data = (rng.random(npix) * 10.0 ** rng.integers(-3, 3, npix)).astype(dtype)
            chunks = None if chunk_rows is None else (chunk_rows,)
            compression = {"compression": "gzip", "compression_opts": 9, "shuffle": True} if chunks else {}
            dataset = f.create_dataset(name, data=data, chunks=chunks, **compression)
            dataset.attrs["nside"] = [nside]
            dataset.attrs["units"] = units
            dataset.attrs["zmin"] = [0.1 * seed]  # differs between files, as each file is a different part
            values[name] = data
        f["NotAMap"] = np.arange(10)  # no nside: not summed
    return values


@pytest.fixture
def inputs(tmp_path):
    """
    Write the input files, file_0.hdf5 to file_3.hdf5.

    Returns (their filename format, {file number: {map name: values}}).
    """
    infile_format = str(tmp_path / "file_{file_nr}.hdf5")
    values = {nr: write_input(infile_format.format(file_nr=nr), nr) for nr in FILE_NUMBERS}
    return infile_format, values


def expected_sums(values, file_numbers):
    """Return the sum of each map from the given files, added in file order with double precision."""
    sums = {}
    for name, (_, _, dtype) in MAPS.items():
        total = np.zeros(len(values[file_numbers[0]][name]), dtype=np.int64 if dtype == np.int64 else np.float64)
        for nr in file_numbers:
            total += values[nr][name]
        sums[name] = total.astype(dtype)
    return sums


@pytest.mark.parametrize("chunk_size", [None, 1, 777, 10_000, 10**8])
@pytest.mark.parametrize("map_names", [["common"], ["Big", "Counts", "Double", "Small"]], ids=["common", "named"])
def test_maps_summed(inputs, tmp_path, chunk_size, map_names):
    """
    Test that each summed map is the sum of the maps from the input files, where the summed map keeps the first file's
    attributes, dtype and HDF5 chunks, with the groups lightcone_io needs.
    """
    infile_format, values = inputs
    outfile = tmp_path / "summed.hdf5"
    healpix_map_utils.sum_maps(list(FILE_NUMBERS), infile_format, str(outfile), map_names, chunk_size=chunk_size)

    expected = expected_sums(values, list(FILE_NUMBERS))
    with h5py.File(outfile, "r") as f, h5py.File(infile_format.format(file_nr=0), "r") as first:
        assert sorted(name for name in f if "nside" in f[name].attrs) == sorted(MAPS)
        assert "NotAMap" not in f
        assert {"Units", "Shell"} <= set(f)
        for name in MAPS:
            np.testing.assert_array_equal(f[name][...], expected[name])
            assert f[name].dtype == first[name].dtype
            if first[name].chunks is not None:
                assert f[name].chunks == first[name].chunks
            assert (f[name].compression, f[name].compression_opts, f[name].shuffle) == ("gzip", 4, True)
            assert dict(f[name].attrs).keys() == dict(first[name].attrs).keys()
            np.testing.assert_array_equal(f[name].attrs["zmin"], first[name].attrs["zmin"])


def test_compression_chosen(inputs, tmp_path):
    """test that hdf5_dset_kwargs sets how the maps are stored and that {} gives no compression."""
    infile_format, values = inputs
    expected = expected_sums(values, list(FILE_NUMBERS))

    healpix_map_utils.sum_maps(FILE_NUMBERS, infile_format, str(tmp_path / "a.hdf5"), ["common"], hdf5_dset_kwargs={})
    with h5py.File(tmp_path / "a.hdf5", "r") as f:
        assert f["Small"].chunks is None and f["Small"].compression is None  # stored as the input, in one piece
        assert f["Big"].chunks == (10_000,) and f["Big"].compression is None
        np.testing.assert_array_equal(f["Big"][...], expected["Big"])

    kwargs = {"compression": "lzf", "chunks": (2_000,)}
    healpix_map_utils.sum_maps(
        FILE_NUMBERS, infile_format, str(tmp_path / "b.hdf5"), ["Big"], chunk_size=3_000, hdf5_dset_kwargs=kwargs
    )
    with h5py.File(tmp_path / "b.hdf5", "r") as f:
        assert (f["Big"].compression, f["Big"].chunks) == ("lzf", (2_000,))
        np.testing.assert_array_equal(f["Big"][...], expected["Big"])


@pytest.mark.parametrize("chunk_size", [None, 1, 777, 15_000])
def test_each_block_written_once(inputs, tmp_path, chunk_size, monkeypatch):
    """
    Check that the summed maps are never read back in while summing and every pixel of every input map is read once.
    """
    infile_format, _ = inputs
    outfile = str(tmp_path / "summed.hdf5")
    reads, writes = [], []
    read_direct, setitem, getitem = h5py.Dataset.read_direct, h5py.Dataset.__setitem__, h5py.Dataset.__getitem__

    def recorded_read(dataset, dest, source_sel=None, dest_sel=None):
        reads.append((dataset.file.filename, dataset.name.lstrip("/"), source_sel.start, source_sel.stop))
        return read_direct(dataset, dest, source_sel, dest_sel)

    def recorded_write(dataset, key, value):
        writes.append((dataset.name.lstrip("/"), key.start, key.stop))
        return setitem(dataset, key, value)

    def no_output_read(dataset, key):
        assert dataset.file.filename != outfile, f"{dataset.name} of the output was read"
        return getitem(dataset, key)

    monkeypatch.setattr(h5py.Dataset, "read_direct", recorded_read)
    monkeypatch.setattr(h5py.Dataset, "__setitem__", recorded_write)
    monkeypatch.setattr(h5py.Dataset, "__getitem__", no_output_read)
    healpix_map_utils.sum_maps(FILE_NUMBERS, infile_format, outfile, ["common"], chunk_size=chunk_size)
    monkeypatch.undo()

    with h5py.File(outfile, "r") as f:
        chunk_rows_of = {name: f[name].chunks[0] for name in MAPS}  # the summed maps are compressed: all chunked
    for name, (nside, _, _) in MAPS.items():
        npix, chunk_rows = 12 * nside**2, chunk_rows_of[name]
        step = npix if chunk_size is None else chunk_size
        step = min(-(-step // chunk_rows) * chunk_rows, npix)  # whole HDF5 chunks of the summed map
        own = sorted((start, stop) for written, start, stop in writes if written == name)
        # the blocks, each written once, cover the map
        assert own == [(start, min(start + step, npix)) for start in range(0, npix, step)], name
        for nr in FILE_NUMBERS:
            filename = infile_format.format(file_nr=nr)
            assert sorted((a, b) for f, n, a, b in reads if (f, n) == (filename, name)) == own, (name, nr)


def test_missing_files_and_maps(inputs, tmp_path, capsys):
    """
    Test missing input files and files without a map are correctly refused or skipped if given skip_missing_file.
    """
    infile_format, values = inputs
    file_numbers = [0, 1, 7, 3]  # no file 7
    with pytest.raises(FileNotFoundError, match="file_7.hdf5"):
        healpix_map_utils.sum_maps(file_numbers, infile_format, str(tmp_path / "a.hdf5"), ["common"])

    outfile = tmp_path / "b.hdf5"
    healpix_map_utils.sum_maps(file_numbers, infile_format, str(outfile), ["common"], skip_missing_file=True)
    expected = expected_sums(values, [0, 1, 3])
    with h5py.File(outfile, "r") as f:
        for name in MAPS:
            np.testing.assert_array_equal(f[name][...], expected[name])

    with h5py.File(infile_format.format(file_nr=2), "a") as f:
        del f["Double"]
    with pytest.raises(KeyError, match="Double not found in .*file_2.hdf5"):
        healpix_map_utils.sum_maps(FILE_NUMBERS, infile_format, str(tmp_path / "c.hdf5"), ["Double"])
    healpix_map_utils.sum_maps(
        FILE_NUMBERS, infile_format, str(tmp_path / "d.hdf5"), ["Double"], skip_missing_file=True
    )
    with h5py.File(tmp_path / "d.hdf5", "r") as f:
        np.testing.assert_array_equal(f["Double"][...], expected_sums(values, [0, 1, 3])["Double"])
    assert "Double missing from" in capsys.readouterr().out

    with pytest.raises(FileNotFoundError, match="none of the input files exist"):
        healpix_map_utils.sum_maps([7, 8], infile_format, str(tmp_path / "e.hdf5"), ["common"], skip_missing_file=True)


def test_maps_that_cannot_be_summed(tmp_path):
    """
    Test that maps of with different shapes or different attrs are refused before the output is written.
    """
    infile_format = str(tmp_path / "file_{file_nr}.hdf5")
    write_input(infile_format.format(file_nr=0), 0)
    write_input(infile_format.format(file_nr=1), 1, units="g")
    with pytest.raises(ValueError, match="Big of .*file_1.hdf5: attribute units differs"):
        healpix_map_utils.sum_maps([0, 1], infile_format, str(tmp_path / "a.hdf5"), ["Big"])
    assert not (tmp_path / "a.hdf5").exists()

    write_input(infile_format.format(file_nr=2), 2, nside_of={"Small": 8})
    with pytest.raises(ValueError, match="Small of .*file_2.hdf5 has shape"):
        healpix_map_utils.sum_maps([0, 2], infile_format, str(tmp_path / "b.hdf5"), ["Small"])

    with pytest.raises(ValueError, match="at least 1"):
        healpix_map_utils.sum_maps([0], infile_format, str(tmp_path / "c.hdf5"), ["Big"], chunk_size=0)


def test_common_maps(inputs):
    """Check get_common_maps lists the maps of every file."""
    infile_format, _ = inputs
    filenames = [infile_format.format(file_nr=nr) for nr in FILE_NUMBERS]
    assert healpix_map_utils.get_common_maps(filenames) == sorted(MAPS)
    with h5py.File(filenames[1], "a") as f:
        del f["Small"]
    assert healpix_map_utils.get_common_maps(filenames) == ["Big", "Counts", "Double"]
    with pytest.raises(ValueError, match="at least one file"):
        healpix_map_utils.get_common_maps([])


@pytest.mark.parametrize("chunk_size", [None, 10_000])
def test_progress(inputs, tmp_path, capsys, chunk_size):
    """
    Test that if progress param is given then each map reports, for every tenth map it reads, the its total and time
    when summed.
    """
    infile_format, _ = inputs
    healpix_map_utils.sum_maps(
        FILE_NUMBERS, infile_format, str(tmp_path / "a.hdf5"), ["Big", "Small"], chunk_size=chunk_size
    )
    printed = capsys.readouterr().out.splitlines()
    for name in ("Big", "Small"):
        lines = [line.strip() for line in printed if line.strip().startswith(f"{name}:")]
        assert 1 <= len(lines) <= 10 and lines[-1].startswith(f"{name}: 100.0 %"), name
        assert f"Summed map: {name}" in printed
    assert "[1/2] Summing Big over 4 files" in printed

    healpix_map_utils.sum_maps(
        FILE_NUMBERS, infile_format, str(tmp_path / "b.hdf5"), ["Big"], chunk_size=chunk_size, progress=False
    )
    printed = capsys.readouterr().out
    assert "Big:" not in printed
