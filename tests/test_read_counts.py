"""Test read_counter.py and record what the particle pipeline reads."""

import os
import threading
import numpy as np
import pytest

h5py = pytest.importorskip("h5py")

from lightcone_helpers import tile_file_pieces  # noqa: E402
from read_counter import (  # noqa: E402
    FakeRemoteDirectory,
    ReadCounter,
    _merged_length,
    check_request_slices,
    max_in_flight,
)
from test_snapshot_lightcone_placement import (  # noqa: E402, F401 the fixtures, used by name
    HALO_SIM,
    PTYPE,
    fake_run_dir,
    fake_runs,
    new_lightcone,
)

# ---- the counter ----


@pytest.fixture
def small_file(tmp_path):
    """A file with a (10, 3) dataset of rows 0..9 and a scalar, and its path."""
    path = tmp_path / "small.hdf5"
    with h5py.File(path, "w") as f:
        f["group/rows"] = np.repeat(np.arange(10.0)[:, None], 3, axis=1)
        f["scalar"] = 7.0
        f["group"].attrs["note"] = "attributes are not reads"
    return path


def test_counter_counts_requests_and_rows(small_file):
    """Each dataset read is one request; rows are counted along the first axis, distinct and read again."""
    with ReadCounter() as counter:
        with h5py.File(small_file, "r") as f:
            rows = f["group/rows"]
            np.testing.assert_array_equal(rows[2:5, 0], [2, 3, 4])
            rows[4:8, :]
            rows[[0, 1, 9]]
            rows[-1]
            rows[...]
            rows[np.arange(10) % 2 == 0]
            rows[0:10:5]
            f["scalar"][()]
            f["group"].attrs["note"]
            np.asarray(rows)  # read_direct, through __array__

    entry = counter.reads[(os.path.realpath(small_file), "/group/rows")]
    assert entry.requests == 8
    assert entry.rows_read == 3 + 4 + 3 + 1 + 10 + 5 + 2 + 10
    assert entry.unique_rows == 10
    assert entry.rows_read_again == entry.rows_read - 10
    assert counter.reads[(os.path.realpath(small_file), "/scalar")].rows_read == 1
    assert counter.opens[os.path.realpath(small_file)] == 1

    totals = counter.totals(lambda name, dataset: dataset.startswith("/group/"))
    assert totals["files"] == 1 and totals["requests"] == 8 and totals["unique_rows"] == 10
    assert totals["reread_factor"] == pytest.approx(entry.rows_read / 10)
    table = counter.format_table()
    assert "/group/rows" in table and "/scalar" in table and "**1 files**" in table


def test_counter_counts_one_read_of_many_slices(small_file):
    """Check that one read of many slices is one request."""
    from swiftlet import hdf5stream_reader as reader

    with ReadCounter() as counter:
        with reader.open_file(small_file) as f:
            reader.read_slices(f["group/rows"], [0, 5], [2, 3])

    entry = counter.reads[(os.path.realpath(small_file), "/group/rows")]
    assert (entry.requests, entry.rows_read) == (1, 5)


def test_counter_counts_only_reads_while_active(small_file, tmp_path):
    """
    Files opened to write, reads before or after the counter, and the File objects h5py makes for dataset.file are
    not counted; h5py is restored afterwards.
    """
    originals = (h5py.File.__init__, h5py.Dataset.__getitem__, h5py.Dataset.read_direct)
    with h5py.File(small_file, "r") as f:
        f["group/rows"][0]  # before: not counted
        with ReadCounter() as counter:
            with h5py.File(tmp_path / "written.hdf5", "w") as out:
                out["x"] = np.zeros(3)
            f["group/rows"].file.filename  # a File made from an open file id
            f["group/rows"][1]
        f["group/rows"][2]  # after: not counted

    assert (h5py.File.__init__, h5py.Dataset.__getitem__, h5py.Dataset.read_direct) == originals
    assert not counter.opens  # the file was opened before the counter started
    assert counter.reads[(os.path.realpath(small_file), "/group/rows")].requests == 1
    assert len(counter.reads) == 1


def test_merged_length():
    """Distinct rows of overlapping, touching and separate ranges."""
    assert _merged_length([]) == 0
    assert _merged_length([(0, 5), (3, 8), (8, 10), (20, 21), (4, 6)]) == 11


# ---- the fake remote service ----


def test_fake_remote_request_slices(small_file):
    """request_slices returns the slices joined in one request; files opened and requests are logged."""
    remote = FakeRemoteDirectory(small_file.parent)
    with remote[small_file.name] as f:
        assert "rows" in f["group"] and f["group"].attrs["note"] == "attributes are not reads"
        rows = f["group/rows"]
        assert rows.shape == (10, 3) and len(rows) == 10
        values = rows.request_slices([np.s_[1:3, :], np.s_[5:6, :], np.s_[8:10, :]])
        np.testing.assert_array_equal(values[:, 0], [1, 2, 5, 8, 9])
        np.testing.assert_array_equal(rows[4:6][:, 0], [4, 5])
    with remote[str(small_file)] as f:  # an absolute path inside the directory
        f["scalar"][()]

    assert remote.log.opens["small.hdf5"] == 2
    assert [(r.dataset, r.nr_slices, r.rows) for r in remote.log.requests] == [
        ("/group/rows", 3, 5),
        ("/group/rows", 1, 2),
        ("/scalar", 1, 1),
    ]
    assert len(remote.log.requests_of(dataset="/group/rows")) == 2


@pytest.mark.parametrize(
    "slices, rule",
    [
        ([np.s_[5:6, :], np.s_[1:3, :]], "ascending"),
        ([np.s_[1:4, :], np.s_[3:6, :]], "overlap"),
        ([np.s_[1:3, 0:2], np.s_[5:6, 0:3]], "other dimensions"),
        ([np.s_[0:6:2, :]], "first dimension only"),
        ([np.s_[:3, :]], "start and stop"),
        ([np.s_[3, :]], "must be a slice"),
    ],
)
def test_fake_remote_rules(small_file, slices, rule):
    """Slices breaking a rule of the hdfstream service are refused, naming the rule, and make no request."""
    remote = FakeRemoteDirectory(small_file.parent)
    with remote[small_file.name] as f, pytest.raises(ValueError, match=rule):
        f["group/rows"].request_slices(slices)
    assert not remote.log.requests


def test_check_request_slices_ranges():
    """The first-dimension ranges of valid slices, touching ones included."""
    assert check_request_slices([np.s_[0:2], np.s_[2:4], np.s_[7:9]], 1) == [(0, 2), (2, 4), (7, 9)]
    assert check_request_slices([], 2) == []


def test_max_in_flight_by_hand():
    """The most intervals overlapping at once; one starting when another ends doesn't overlap it."""
    assert max_in_flight([]) == 0
    assert max_in_flight([(0, 1)]) == 1
    assert max_in_flight([(0, 2), (1, 3), (2.5, 4)]) == 2
    assert max_in_flight([(0, 1), (1, 2), (2, 3)]) == 1
    assert max_in_flight([(0, 10), (1, 2), (1.5, 3), (1.8, 1.9)]) == 4


def test_fake_remote_times_requests(small_file):
    """Each request records when it started and ended, a delay makes it last at least that long, and totals add up."""
    remote = FakeRemoteDirectory(small_file.parent, delay=0.02)
    with remote[small_file.name] as f:
        f["group/rows"].request_slices([np.s_[0:2, :], np.s_[4:7, :]])
        f["group/rows"][8:10]
    for request in remote.log.requests:
        assert request.end - request.start >= 0.02
    assert remote.log.requests[0].end <= remote.log.requests[1].start
    assert remote.log.totals() == {"files": 1, "opens": 1, "requests": 2, "slices": 3, "rows": 7, "max_in_flight": 1}


# check what the particle pipeline reads

PIPELINE_CASES = [
    pytest.param((1, 2, 3), 5.0, (0.05, 0.25), "cube", id="beam_5deg"),
    pytest.param((0, 0, 1), 20.0, (0.05, 0.25), "cube", id="beam_20deg"),
    pytest.param(None, None, (0.1, 0.2), "cube", id="all_sky_cube"),
    pytest.param(None, None, (0.1, 0.2), "sphere", id="all_sky_sphere"),
]


def count_particle_reads(beam_vector, ang_radius_deg, redshift_range, orientation_lock):
    """
    Place the fake halo simulation's particles in a shell while counting the reads.

    Returns (lightcone, placed particles, ReadCounter).
    """
    lightcone = new_lightcone(HALO_SIM, beam_vector, orientation_lock, ang_radius_deg=ang_radius_deg)
    with ReadCounter() as counter:
        particles = lightcone.place_snapshot_particles_in_shell(
            redshift_range, property_names=["ParticleIDs", "Coordinates"], particle_types=PTYPE
        )[PTYPE]
    return lightcone, particles, counter


def planned_rows(lightcone):
    """
    Returns {real path of a snapshot file: distinct particle rows in the cells planned from it}, over every tile.
    """
    ranges = {}
    for spec in tile_file_pieces(lightcone.last_shell):
        filename = os.path.realpath(lightcone.simulation.snapshot_file(spec.snap_nr, spec.file_nr))
        ranges.setdefault(filename, []).extend(
            (int(offset), int(offset + length)) for offset, length in zip(spec.offsets, spec.lengths) if length > 0
        )
    return {filename: _merged_length(file_ranges) for filename, file_ranges in ranges.items()}


@pytest.mark.parametrize("beam_vector, ang_radius_deg, redshift_range, orientation_lock", PIPELINE_CASES)
def test_pipeline_reads_the_planned_cells(fake_runs, beam_vector, ang_radius_deg, redshift_range, orientation_lock):
    """
    Test that the coordinates read are exactly,  only planned files are read, each snapshot's cell metadata is read once
    and that counting changes nothing.
    """
    lightcone, particles, counter = count_particle_reads(beam_vector, ang_radius_deg, redshift_range, orientation_lock)
    planned = planned_rows(lightcone)
    coordinates = {
        filename: entry for (filename, dataset), entry in counter.reads.items() if dataset == f"/{PTYPE}/Coordinates"
    }
    assert set(coordinates) == set(planned)
    for filename, entry in coordinates.items():
        assert entry.unique_rows == planned[filename], filename

    totals = counter.totals(ReadCounter.particle_datasets)
    assert totals["rows_read_again"] == 0, counter.format_table(ReadCounter.particle_datasets)

    # each particle file opened once
    particle_files = {row["file"] for row in counter.rows(ReadCounter.particle_datasets)}
    cell_files = {row["file"] for row in counter.rows(ReadCounter.cell_datasets)}
    opens = {filename: counter.opens[filename] - (filename in cell_files) for filename in particle_files}
    assert set(opens.values()) == {1}, counter.format_table(ReadCounter.particle_datasets)

    # one read of each cell metadata dataset per snapshot of the shell
    snapshots = {int(n) for n in lightcone.last_shell.snapshots}
    cell_reads = counter.totals(ReadCounter.cell_datasets)
    assert cell_reads["files"] == len(snapshots)
    for (filename, dataset), entry in counter.reads.items():
        if ReadCounter.cell_datasets(filename, dataset):
            assert entry.requests == 1, (filename, dataset)

    # the same particles without the counter
    again = lightcone.place_snapshot_particles_in_shell(
        redshift_range, property_names=["ParticleIDs", "Coordinates"], particle_types=PTYPE
    )[PTYPE]
    np.testing.assert_array_equal(np.sort(particles["ParticleIDs"].value), np.sort(again["ParticleIDs"].value))
