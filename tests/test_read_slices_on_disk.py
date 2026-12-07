#!/bin/env python
import h5py
import numpy as np
import pytest

from swiftlet import hdf5stream_reader as reader
from swiftlet.snapshot_lightcone import HaloCatalogueSpec, HaloShellRead, SnapshotLightcone
from swiftlet.soap_reader import soap_catalogue_layout

NR_ROWS = 10_000


def random_slices(rng, nr_rows, nr_slices, longest):
    """
    Returns random slices in ascending order that do not not overlap, where some slices are adjacent, some are long or
    empty.
    """
    lengths = rng.integers(0, longest, nr_slices)
    gaps = rng.choice([0, 1, 5, 300, 2000], nr_slices)  # adjacent, close, and further than a chunk apart
    starts = np.cumsum(gaps + np.concatenate([[0], lengths[:-1]]))
    keep = starts + lengths <= nr_rows
    return starts[keep], lengths[keep]


def expected(data, starts, lengths):
    """Join the slices and read the whole array."""
    parts = [data[int(start) : int(start) + int(length)] for start, length in zip(starts, lengths)]
    return np.concatenate(parts) if parts else data[:0]


@pytest.fixture(scope="module")
def data_file(tmp_path_factory):
    """Create a file of the same data that is both chunked and contiguous."""
    rng = np.random.default_rng(5)
    data = {
        "coords": rng.random((NR_ROWS, 3), dtype=np.float32),
        "ids": rng.integers(0, 2**31, NR_ROWS).astype(np.uint32),
    }
    filename = tmp_path_factory.mktemp("slices") / "data.hdf5"
    with h5py.File(filename, "w") as f:
        for name, values in data.items():
            f.create_dataset(f"contiguous/{name}", data=values)
            f.create_dataset(f"chunked/{name}", data=values, chunks=(256,) + values.shape[1:])
            f.create_dataset(
                f"gzip/{name}", data=values, chunks=(1000,) + values.shape[1:], compression="gzip", compression_opts=4
            )
            f.create_dataset(f"one_row_chunks/{name}", data=values, chunks=(1,) + values.shape[1:])
    return filename, data


@pytest.mark.parametrize("layout", ["contiguous", "chunked", "gzip", "one_row_chunks"])
@pytest.mark.parametrize("name", ["coords", "ids"])
@pytest.mark.parametrize("block_bytes", [None, 1])
def test_slices_match_numpy(data_file, monkeypatch, layout, name, block_bytes):
    """
    Test that the slices read are the same as for when reading the whole array, regardless of how the dataset is stored
    and how small the blocks are.
    """
    filename, data = data_file

    if block_bytes is None:
        block_bytes = 64 * 2**20

    rng = np.random.default_rng(len(layout) + len(name))
    with h5py.File(filename, "r") as f:
        dataset = f[f"{layout}/{name}"]
        for longest in (3, 50, 1500):
            starts, lengths = random_slices(rng, NR_ROWS, 200, longest)
            np.testing.assert_array_equal(
                reader.read_slices(dataset, starts, lengths, read_block_bytes=block_bytes),
                expected(data[name], starts, lengths),
            )
        # one slice of everything, the first and last rows, and every row as a slice of its own
        for starts, lengths in (([0], [NR_ROWS]), ([0, NR_ROWS - 1], [1, 1]), (np.arange(NR_ROWS), np.ones(NR_ROWS))):
            np.testing.assert_array_equal(
                reader.read_slices(dataset, starts, lengths, read_block_bytes=block_bytes),
                expected(data[name], np.asarray(starts), lengths),
            )


def test_dtype_converted(data_file):
    """Test that the dataset is converted to correct dtype when reading in blocks."""
    filename, data = data_file
    starts, lengths = np.array([0, 10, 300, 5000]), np.array([5, 200, 1, 3000])
    with h5py.File(filename, "r") as f:
        for layout in ("contiguous", "gzip"):
            values = reader.read_slices(f[f"{layout}/ids"], starts, lengths, np.int64)
            assert values.dtype == np.int64
            np.testing.assert_array_equal(values, expected(data["ids"], starts, lengths).astype(np.int64))


@pytest.fixture
def recorded_reads(monkeypatch):
    """
    Record the rows of every dataset (that is stored on disk) when it is read and return a list of (first row, one past
    the last).
    """
    reads = []
    read_direct = h5py.Dataset.read_direct

    def recording(dataset, dest, source_sel=None, dest_sel=None):
        reads.append((source_sel.start, source_sel.stop))
        return read_direct(dataset, dest, source_sel, dest_sel)

    monkeypatch.setattr(h5py.Dataset, "read_direct", recording)
    return reads


def test_each_chunk_read_once(data_file, recorded_reads):
    """
    Test that reading many slices of a chunked dataset decompresses each HDF5 chunk holding a slice once, with no
    overlaps and only chunks holding a slice.
    """
    filename, data = data_file
    rng = np.random.default_rng(11)
    starts, lengths = random_slices(rng, NR_ROWS, 400, 40)
    keep = lengths > 0
    starts, lengths = starts[keep], lengths[keep]
    with h5py.File(filename, "r") as f:
        values = reader.read_slices(f["gzip/coords"], starts, lengths)
    np.testing.assert_array_equal(values, expected(data["coords"], starts, lengths))

    chunk_rows = 1000
    chunks_read = [set(range(first // chunk_rows, (stop - 1) // chunk_rows + 1)) for first, stop in recorded_reads]
    all_read = set().union(*chunks_read)
    assert sum(len(chunks) for chunks in chunks_read) == len(all_read)  # no chunk read twice
    needed = {
        chunk
        for start, length in zip(starts, lengths)
        for chunk in range(start // 1000, (start + length - 1) // 1000 + 1)
    }
    assert all_read == needed  # only chunks holding a slice
    assert len(recorded_reads) <= len(needed) < len(starts)  # fewer reads than slices


def test_contiguous_read_slice_by_slice(data_file, recorded_reads):
    """Check that a dataset that isn't chunked is read directly with one read per slice."""
    filename, _ = data_file
    starts, lengths = np.array([0, 10, 300, 5000]), np.array([5, 200, 1, 3000])
    with h5py.File(filename, "r") as f:
        reader.read_slices(f["contiguous/coords"], starts, lengths)
    assert recorded_reads == [(0, 5), (10, 210), (300, 301), (5000, 8000)]


@pytest.mark.parametrize(
    "starts, lengths, chunk_rows, block_chunks, blocks",
    [
        # all in one chunk: one block
        ([0, 10, 20], [5, 5, 5], 100, 10, [(0, 1)]),
        # slices in neighbouring chunks: one run, one block
        ([0, 150, 250], [5, 10, 5], 100, 10, [(0, 3)]),
        # a whole chunk unused between slices: two runs
        ([0, 50, 350], [5, 60, 5], 100, 10, [(0, 2), (3, 4)]),
        # a run cut into blocks of block_chunks chunks, ending on chunk boundaries
        ([10, 120, 220, 320, 420], [5, 5, 5, 5, 5], 100, 2, [(0, 2), (2, 4), (4, 5)]),
        # a slice longer than a block split between blocks, sharing no chunk with the slice before or after
        ([0, 10, 5000], [5, 400, 5], 100, 2, [(0, 2), (2, 4), (4, 5), (50, 51)]),
        # a slice starting in the chunk the one before ends in
        ([0, 150], [120, 100], 100, 1, [(0, 1), (1, 2), (2, 3)]),
    ],
)
def test_chunk_blocks(starts, lengths, chunk_rows, block_chunks, blocks):
    """
    Check that the chunks holding slices are cut into blocks of whole chunks and no chunk is spread over two blocks.
    """
    starts, lengths = np.array(starts), np.array(lengths)
    first, stop = reader._dset_chunk_blocks(starts, starts + lengths, chunk_rows, block_chunks)
    assert list(zip(first.tolist(), stop.tolist())) == blocks


def test_many_slices_few_reads(tmp_path, recorded_reads):
    """
    Using 40 000 slices of a chunked dataset, check that they are read in one read per run of chunks and not by
    selecting every slice at once.
    """
    values = np.arange(400_000, dtype=np.int64)
    with h5py.File(tmp_path / "many.hdf5", "w") as f:
        f.create_dataset("rows", data=values, chunks=(4096,), compression="gzip")
    starts, lengths = np.arange(0, 400_000, 10), np.full(40_000, 3)
    with h5py.File(tmp_path / "many.hdf5", "r") as f:
        read = reader.read_slices(f["rows"], starts, lengths)
    np.testing.assert_array_equal(read, (starts[:, None] + np.arange(3)).ravel())
    assert len(recorded_reads) == 1  # 3.2 MB: one block


def test_soap_catalogue_layout(tmp_path):
    """Test the number of rows of a catalogue, and the rows of whole HDF5 chunks of the properties are read together."""
    with h5py.File(tmp_path / "soap.hdf5", "w") as f:
        f.create_dataset("InputHalos/HaloCentre", shape=(5000, 3), dtype=np.float32, chunks=(400, 3))
        f.create_dataset("InputHalos/HaloCatalogueIndex", shape=(5000,), dtype=np.int64, chunks=(600,))
        f.create_dataset("InputHalos/Contiguous", shape=(5000,), dtype=np.int64)
        f.create_dataset("InputHalos/Odd", shape=(5000,), dtype=np.int64, chunks=(997,))
    names = ["InputHalos/HaloCentre", "InputHalos/HaloCatalogueIndex"]
    assert soap_catalogue_layout(tmp_path / "soap.hdf5", names) == (5000, 1200)  # lcm(400, 600)
    assert soap_catalogue_layout(tmp_path / "soap.hdf5", ["InputHalos/Contiguous"]) == (5000, 1)
    assert soap_catalogue_layout(tmp_path / "soap.hdf5", ["InputHalos/HaloCentre", "InputHalos/Odd"]) == (5000, 997)


@pytest.mark.parametrize(
    "chunk_size, nr_chunks_min, step, expected_starts",
    [
        (700, 1, 1, [0, 700, 1400, 2100]),  # not chunked: as asked
        (700, 1, 1200, [0, 1200]),  # rounded up to whole HDF5 chunks
        (None, 4, 1200, [0, 1200]),  # split between 4 ranks, each piece whole chunks
        (None, 4, 100, [0, 600, 1200, 1800]),
        (5000, 1, 1200, [0]),
    ],
)
def test_halo_read_chunks_are_whole_hdf5_chunks(chunk_size, nr_chunks_min, step, expected_starts):
    """and the docs blocks pass. Without mpi4py, 2 tests fail; checking whether they’re
    Check the pieces of a SOAP catalogue read by place_halos_in_shell start on HDF5 chunk boundaries and cover the whole
    chunks.
    """
    shell = HaloShellRead(settings=(), shell_z=(0.1, 0.2), snapshots=np.array([7]), z_ranges={})
    shell.catalogues.append(HaloCatalogueSpec(7, (0, 0, 0), "soap_0007.hdf5", (0.1, 0.2)))
    shell.catalogue_lengths[7] = 2300
    shell.catalogue_steps[7] = step
    chunks = SnapshotLightcone._SnapshotLightcone__halo_read_chunks(None, shell, chunk_size, nr_chunks_min)
    assert [chunk.start for chunk in chunks] == expected_starts
    assert chunks[-1].stop == 2300
    assert all(a.stop == b.start for a, b in zip(chunks[:-1], chunks[1:]))


@pytest.mark.parametrize("block_chunks", [1, 2, 3, 1000])
def test_large_chunks_decompressed_once(tmp_path, monkeypatch, block_chunks):
    """
    Test that Chunks larger than the HDF5 default chunk cache aren't kept between reads, so no two reads share a
    chunk, each read starts and ends on chunk boundaries and cover every chunk holding a slice exactly once.
    """
    chunk_rows = 40_000  # 40 000 x 3 float64: 960 kB
    rng = np.random.default_rng(3)
    data = rng.random((40 * chunk_rows + 123, 3))  # the last chunk part filled
    with h5py.File(tmp_path / "big_chunks.hdf5", "w") as f:
        f.create_dataset("coords", data=data, chunks=(chunk_rows, 3), compression="gzip", shuffle=True)

    reads = []
    read_direct = h5py.Dataset.read_direct

    def recording(dataset, dest, source_sel=None, dest_sel=None):
        reads.append((source_sel.start, source_sel.stop))
        return read_direct(dataset, dest, source_sel, dest_sel)

    monkeypatch.setattr(h5py.Dataset, "read_direct", recording)
    block_bytes = block_chunks * chunk_rows * 3 * 8

    #  ~3000 rows and slices of rows to read
    # merge neighbouring rows

    sizes = rng.poisson(3000, len(data) // 3000)

    cell_starts = np.cumsum(sizes) - sizes

    picked = np.sort(rng.choice(len(sizes), len(sizes) // 3, replace=False))  # pick approx a third of them
    starts, lengths = cell_starts[picked], sizes[picked]
    keep = np.concatenate([[True], starts[1:] >= starts[:-1] + lengths[:-1]]) & (lengths > 0)
    starts, lengths = list(starts[keep]), list(lengths[keep])
    long_start = (starts[-1] + lengths[-1]) + 10  # include a long slice crossing many chunks
    starts.append(long_start)
    lengths.append(len(data) - long_start)  # to the last row
    starts, lengths = np.array(starts), np.array(lengths)

    # test with a chunk cache that is too small to keep a chunk between reads, e.g. FLAMINGO's 25 MB chunks with HDF5's
    # default cache (1 MB).
    # Set cache here so the test doesn't depend on the HDF5 version
    with h5py.File(tmp_path / "big_chunks.hdf5", "r", rdcc_nbytes=chunk_rows * 3 * 8 // 2) as f:
        assert f["coords"].id.get_access_plist().get_chunk_cache()[1] < chunk_rows * 3 * 8  # cache too small
        values = reader.read_slices(f["coords"], starts, lengths, read_block_bytes=block_bytes)
    np.testing.assert_array_equal(values, expected(data, starts, lengths))

    chunks_read = [range(first // chunk_rows, (stop - 1) // chunk_rows + 1) for first, stop in reads]
    flat = [chunk for chunks in chunks_read for chunk in chunks]
    needed = {c for a, n in zip(starts, lengths) for c in range(a // chunk_rows, (a + n - 1) // chunk_rows + 1)}
    assert len(flat) == len(set(flat))  # no chunk decompressed twice
    assert set(flat) == needed  # every chunk holding a slice, and no other
    if block_chunks < 1000:
        assert len(reads) >= -(-len(needed) // block_chunks) > 1  # many block boundaries, so this was tested
    for first, stop in reads:  # whole chunks, but where the slices start or end
        assert first % chunk_rows == 0 or first in set(starts)
        assert stop % chunk_rows == 0 or stop in set(starts + lengths)
