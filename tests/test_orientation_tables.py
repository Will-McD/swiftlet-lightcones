#!/bin/env python
"""
Orientation table tests.

Tests of the orientation tables of the snapshot tiles:
    - the default tables
    - generating tables with every distinct orientation
    - checking tables
    - reading + writing .yaml or .yml files

"""

import itertools
import numpy as np
import pytest

pytest.importorskip("yaml")

from swiftlet import snapshot_orientation as so
from clashing_orientation_tables import CLASHING_FINGERPRINT, clashing_tables  # noqa: E402


def orientation_keys(tables):
    """
    Each row of the tables as a hashable key: the matrix of its quarter turns and reflections, and its cell shift.
    """
    keys = []
    for turns, reflections, shift in zip(tables["QuarterTurns"], tables["Reflections"], tables["CellShifts"]):
        matrix = so._build_rotation_matrix(turns * 90.0, degrees=True) * reflections[np.newaxis, :]
        keys.append(tuple(np.rint(matrix).astype(int).ravel()) + tuple(int(n) for n in shift))
    return keys


# The fingerprints of the installed tables.
# To keep reproducibility these should not change.
DEFAULT_FINGERPRINT = "7006e905808e256f"
CUBE_QUARTER_SPACING_FINGERPRINT = "1162d17084cffd9a"
SPHERE_QUARTER_SPACING_FINGERPRINT = "9b3bb6051251e66a"


def test_installed_tables():
    """
    Test that the default tables are installed and accessible:
        - default:   a no-clash table to used to build lightcones
        - no_reorientation: one row that leaves every tile unchanged, the same as UNCHANGED_TABLES
    """

    assert so.DEFAULT_ORIENTATION_TABLE == "default"

    assert so.INSTALLED_ORIENTATION_TABLES == (
        "default",
        "no_reorientation",
        "cube_quarter_spacing",
        "sphere_quarter_spacing",
    )
    v2 = so.default_orientation_tables()

    assert so.orientation_tables_fingerprint(v2) == DEFAULT_FINGERPRINT
    assert len(v2["QuarterTurns"]) == 5184

    for name in ("QuarterTurns", "CellShifts"):
        np.testing.assert_array_equal(v2[name][0], [0, 0, 0])

    np.testing.assert_array_equal(v2["Reflections"][0], [1, 1, 1])

    keys = orientation_keys(v2)
    assert len(set(keys)) == len(keys), "orientations repeated in default"

    turns_and_reflections = [key[:9] for key in keys]
    assert len(set(turns_and_reflections)) == 48
    assert set(np.unique(turns_and_reflections, axis=0, return_counts=True)[1]) == {108}
    assert np.all(np.isin(v2["CellShifts"], so.EIGHTH_SHIFT_VALUES))

    # read by name, as a lightcone does
    for name, fingerprint in (
        ("default", DEFAULT_FINGERPRINT),
        ("default", DEFAULT_FINGERPRINT),
        ("no_reorientation", so.orientation_tables_fingerprint(so.check_orientation_tables(UNCHANGED_TABLES))),
        ("cube_quarter_spacing", CUBE_QUARTER_SPACING_FINGERPRINT),
        ("sphere_quarter_spacing", SPHERE_QUARTER_SPACING_FINGERPRINT),
    ):
        assert so.orientation_tables_fingerprint(so.read_orientation_tables(name)) == fingerprint

    # no_reorientation is one row: no quarter turns, no reflections (+1) and no cell shifts
    unchanged = so.default_orientation_tables("no_reorientation")
    assert len(unchanged["QuarterTurns"]) == 1

    for name, value in (("QuarterTurns", 0), ("Reflections", 1), ("CellShifts", 0)):
        np.testing.assert_array_equal(unchanged[name], [[value] * 3])

    # the installed files are YAML, which any YAML reader reads as the same tables
    yaml = pytest.importorskip("yaml")
    quarter = so.default_orientation_tables("cube_quarter_spacing")
    name_table_to_test = (
        ("default", v2),
        ("no_reorientation", unchanged),
        ("cube_quarter_spacing", quarter),
        ("sphere_quarter_spacing", so.default_orientation_tables("sphere_quarter_spacing")),
    )
    for name, tables in name_table_to_test:
        with open(so.installed_orientation_table_file(name)) as f:
            contents = yaml.safe_load(f)

        assert contents["name"] == name and contents["fingerprint"] == so.orientation_tables_fingerprint(tables)
        assert contents["columns"] == list(so.ORIENTATION_TABLE_COLUMNS)

        rows = np.column_stack([tables[n] for n in so.ORIENTATION_TABLE_NAMES])
        np.testing.assert_array_equal(np.array(contents["rows"]), rows)

    # each call gives its own copy, so changing it doesn't change the installed tables
    v2["CellShifts"][0] = 1
    assert so.orientation_tables_fingerprint(so.default_orientation_tables()) == DEFAULT_FINGERPRINT


def test_installed_tables_are_those_of_the_tool():
    """
    The installed default_v1 tables are the rows copied into tools/make_installed_orientation_tables.py.
    """
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "tools" / "make_installed_orientation_tables.py"
    spec = importlib.util.spec_from_file_location("make_installed_orientation_tables", path)
    tool = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(tool)

    # check all fingerprints together,
    # first read tables and fingerprints to compare to hard coded copies above

    unchanged = so.orientation_tables_fingerprint(so.default_orientation_tables("no_reorientation"))
    assert so.orientation_tables_fingerprint(tool.tables_from_rows(tool.NO_REORIENTATION_ROWS)) == unchanged

    quarter = tool.tables_from_rows(tool.CUBE_QUARTER_SPACING_ROWS)
    assert so.orientation_tables_fingerprint(quarter) == CUBE_QUARTER_SPACING_FINGERPRINT

    sphere = tool.tables_from_rows(tool.SPHERE_QUARTER_SPACING_ROWS)
    assert so.orientation_tables_fingerprint(sphere) == SPHERE_QUARTER_SPACING_FINGERPRINT

    assert tool.FINGERPRINTS == {
        "default": DEFAULT_FINGERPRINT,
        "no_reorientation": unchanged,
        "cube_quarter_spacing": CUBE_QUARTER_SPACING_FINGERPRINT,
        "sphere_quarter_spacing": SPHERE_QUARTER_SPACING_FINGERPRINT,
    }


@pytest.mark.parametrize("nr_cells_axis", [16, 32])
def test_default_is_clash_free(nr_cells_axis):
    """
    Check that no two rows of default make a cell touch its own copy across the face between neighbouring tiles (64
    cells per axis is checked by tools/make_default_orientation_tables.py --check 64, as it takes minutes).
    """
    assert so.tables_are_clash_free(so.default_orientation_tables(), nr_cells_axis) == 0

    # tables that do make cells clash are caught: the first default tables (tests/clashing_orientation_tables.py)
    clashing = clashing_tables()
    assert so.orientation_tables_fingerprint(clashing) == CLASHING_FINGERPRINT
    assert so.tables_are_clash_free(clashing, nr_cells_axis) > 0


@pytest.mark.slow
def test_generator_makes_the_installed_default():
    """
    generate_clash_free_tables, as tools/make_default_orientation_tables.py calls it, makes exactly the installed
    default tables.
    """
    tables = so.generate_clash_free_tables(seed=21)
    assert so.orientation_tables_fingerprint(tables) == DEFAULT_FINGERPRINT


def test_cell_shifts_in_cells():
    """
    Shifts in eighths of the box are whole cells for multiples of 8 cells per axis; anything else is refused.
    """
    np.testing.assert_array_equal(so.cell_shifts_in_cells([1, -3, 4], 32), [4, -12, 16])
    np.testing.assert_array_equal(so.cell_shifts_in_cells([1, -3, 4], [16, 64, 8]), [2, -24, 4])

    for nr_cells_axis in (10, 4, 0):
        with pytest.raises(ValueError, match="multiple of 8"):
            so.cell_shifts_in_cells([1, 0, 0], nr_cells_axis)

    with pytest.raises(ValueError, match="CellShifts must be a multiple of 1/8"):
        so.check_orientation_tables(
            {"QuarterTurns": [[0, 0, 0]], "Reflections": [[1, 1, 1]], "CellShifts": [[5, 0, 0]]}
        )

    with pytest.raises(ValueError, match="CellShifts must be a multiple of 1/8"):
        so.check_orientation_tables(
            {"QuarterTurns": [[0, 0, 0]], "Reflections": [[1, 1, 1]], "CellShifts": [[-4, 0, 0]]}
        )


def test_tables_in_whole_cells_are_refused(tmp_path):
    """
    Test that tables or files with units of cell shifts not equal to 1/8 are refused.
    """
    tables = {
        "QuarterTurns": [[0, 0, 0], [1, 0, 0]],
        "Reflections": [[1, 1, 1], [-1, 1, 1]],
        "CellShifts": [[0, 0, 0], [2, 0, -1]],
    }

    with pytest.raises(ValueError, match="incorrect units"):
        so.check_orientation_tables(dict(tables, cell_shift_unit="cells"))

    assert so.orientation_tables_fingerprint(
        dict(tables, cell_shift_unit="eighths")
    ) == so.orientation_tables_fingerprint(tables)

    filename = tmp_path / "tables.yaml"
    fingerprint = so.write_orientation_tables(filename, tables=tables)

    assert so.orientation_tables_fingerprint(so.read_orientation_tables(filename)) == fingerprint

    filename.write_text(filename.read_text().replace("cell_shift_unit: eighths", "cell_shift_unit: cells"))

    with pytest.raises(ValueError, match="incorrect units"):
        so.read_orientation_tables(filename)


def test_generated_tables_hold_every_distinct_orientation():
    tables = so.generate_orientation_tables()
    keys = orientation_keys(tables)

    # test keys are consistent for allowed ranges
    assert len(keys) == 48 * 8**3 == 24576
    assert len(set(keys)) == len(keys), "orientations repeated in the generated tables"
    assert len({key[:9] for key in keys}) == 48  # every signed permutation of the axes
    assert set(np.unique(tables["CellShifts"]).tolist()) == set(so.EIGHTH_SHIFT_VALUES)

    # the first row leaves the box unchanged
    np.testing.assert_array_equal(tables["QuarterTurns"][0], [0, 0, 0])
    np.testing.assert_array_equal(tables["Reflections"][0], [1, 1, 1])
    np.testing.assert_array_equal(tables["CellShifts"][0], [0, 0, 0])


def test_generated_tables_are_reproducible():
    same = [so.generate_orientation_tables(seed=3) for _ in range(2)]
    other = so.generate_orientation_tables(seed=4)
    assert so.orientation_tables_fingerprint(same[0]) == so.orientation_tables_fingerprint(same[1])
    assert so.orientation_tables_fingerprint(other) != so.orientation_tables_fingerprint(same[0])
    assert set(orientation_keys(other)) == set(orientation_keys(same[0]))  # the same rows, in another order


def test_generated_tables_options():
    tables = so.generate_orientation_tables(n_rows=100)
    assert len(tables["QuarterTurns"]) == 100

    np.testing.assert_array_equal(tables["CellShifts"][0], [0, 0, 0])
    np.testing.assert_array_equal(
        so.generate_orientation_tables(n_rows=100)["CellShifts"], so.generate_orientation_tables()["CellShifts"][:100]
    )

    tables = so.generate_orientation_tables(cell_shift_values=(0, 2, -2, 4))

    assert len(tables["QuarterTurns"]) == 48 * 4**3 and set(np.unique(tables["CellShifts"]).tolist()) == {0, 2, -2, 4}

    with pytest.raises(ValueError):
        so.generate_orientation_tables(n_rows=0)

    with pytest.raises(ValueError):
        so.generate_orientation_tables(n_rows=24577)

    with pytest.raises(ValueError):
        so.generate_orientation_tables(cell_shift_values=(1, 2))  # no 0

    with pytest.raises(ValueError, match="CellShifts must be a multiple of 1/8"):
        so.generate_orientation_tables(cell_shift_values=(0, 8))  # not in eighths


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda t: t.pop("CellShifts"), "missing"),
        (lambda t: t.update(CellShifts=t["CellShifts"][:-1]), "same number of rows"),
        (lambda t: t.update(Reflections=np.where(t["Reflections"] > 0, 2, -1)), "Reflections"),
        (lambda t: t.update(QuarterTurns=t["QuarterTurns"] + 0.5), "whole numbers"),
        (lambda t: t.update(QuarterTurns=t["QuarterTurns"][:, :2]), "shape"),
    ],
)
def test_invalid_tables_are_refused(change, message):
    tables = dict(so.default_orientation_tables())
    change(tables)
    with pytest.raises(ValueError, match=message):
        so.check_orientation_tables(tables)


def test_write_and_read_tables(tmp_path):
    """
    Test that Generated tables do not change between reading and writing when read back.
    """
    filename = tmp_path / "orientations.yaml"

    fingerprint = so.write_orientation_tables(filename, seed=5)

    tables = so.read_orientation_tables(filename)

    expected = so.generate_orientation_tables(seed=5)

    for name in so.ORIENTATION_TABLE_NAMES:
        np.testing.assert_array_equal(tables[name], expected[name])

    assert so.orientation_tables_fingerprint(tables) == fingerprint

    so.write_orientation_tables(filename, tables=so.default_orientation_tables())

    assert so.orientation_tables_fingerprint(so.read_orientation_tables(filename)) == so.orientation_tables_fingerprint(
        so.default_orientation_tables()
    )


def test_write_and_read_yaml_tables(tmp_path):
    """
    Tables written to a .yaml file read back exactly, also with yaml.safe_load, with what describes them.
    """
    yaml = pytest.importorskip("yaml")
    filename = tmp_path / "orientations.yaml"
    fingerprint = so.write_orientation_tables(filename, seed=5, attributes={"made_by": "me", "checked_for": [16, 32]})
    tables = so.read_orientation_tables(filename)
    expected = so.generate_orientation_tables(seed=5)

    for name in so.ORIENTATION_TABLE_NAMES:
        np.testing.assert_array_equal(tables[name], expected[name])

    assert so.orientation_tables_fingerprint(tables) == fingerprint

    with open(filename) as f:
        contents = yaml.safe_load(f)

    assert contents["fingerprint"] == fingerprint and contents["number_of_rows"] == 24576
    assert contents["seed"] == 5 and contents["generated"] is True and contents["cell_shift_unit"] == "eighths"
    assert contents["made_by"] == "me" and contents["checked_for"] == [16, 32]

    np.testing.assert_array_equal(np.array(contents["rows"])[:, 6:], expected["CellShifts"])


def test_yaml_tables_written_by_hand(tmp_path):
    """
    A YAML file laid out differently (rows in block style, no fingerprint) reads as the same tables; a file whose rows
    no longer match its fingerprint, or with the wrong columns or rows, is refused.
    """
    columns = "[" + ", ".join(so.ORIENTATION_TABLE_COLUMNS) + "]"
    by_hand = tmp_path / "by_hand.yml"
    by_hand.write_text(
        f"# my tables\ncell_shift_unit: eighths\ncolumns: {columns}\nrows:\n"
        "  - [0, 0, 0, 1, 1, 1, 0, 0, 0]\n  -\n    - 1\n    - 0\n    - 0\n    - -1\n    - 1\n"
        "    - 1\n    - 2\n    - 0\n    - -1\n"
    )
    tables = so.read_orientation_tables(by_hand)
    np.testing.assert_array_equal(tables["CellShifts"], [[0, 0, 0], [2, 0, -1]])

    filename = tmp_path / "edited.yaml"
    so.write_orientation_tables(filename, tables=REFLECT_X_TABLES)
    filename.write_text(filename.read_text().replace("-1, 1, 1, 0, 0, 0]", "-1, 1, 1, 1, 0, 0]"))
    with pytest.raises(ValueError, match="changed since it was written"):
        so.read_orientation_tables(filename)
    for name, text, message in (
        ("columns.yaml", "columns: [a, b]\nrows:\n  - [1, 2]\n", "columns must be"),
        ("short.yaml", f"columns: {columns}\nrows:\n  - [0, 0, 0, 1, 1, 1, 0, 0]\n", "list of 9 values"),
        ("words.yaml", f"columns: {columns}\nrows:\n  - [0, 0, 0, 1, 1, 1, 0, 0, x]\n", "only numbers"),
        ("no_rows.yaml", "name: nothing\n", "no 'rows'"),
    ):
        (tmp_path / name).write_text(text)
        with pytest.raises(ValueError, match=message):
            so.read_orientation_tables(tmp_path / name)


def test_reading_a_file_without_tables_fails(tmp_path):
    """
    Test that a .yaml file that is not orientation table is refused with a clear error.
    """
    for name, contents in (
        ("binary.yaml", b"\x89HDF\r\n\x1a\n\x00\x00"),
        ("not_yaml.yaml", b"rows: [1, 2\n  - ]: :"),
        ("no_rows.yaml", b"name: nothing\n"),
    ):
        (tmp_path / name).write_bytes(contents)
        with pytest.raises(ValueError, match="not an orientation table file"):
            so.read_orientation_tables(tmp_path / name)


def test_only_yaml_files(tmp_path):
    """
    Orientation tables are written and read only as YAML files: any other file name is refused.
    """
    for name in ("tables.hdf5", "tables.txt", "tables"):
        with pytest.raises(ValueError, match="must end in .yaml"):
            so.write_orientation_tables(tmp_path / name, tables=REFLECT_X_TABLES)
        (tmp_path / name).write_text("")
        with pytest.raises(ValueError, match="must end in .yaml"):
            so.read_orientation_tables(tmp_path / name)
    so.write_orientation_tables(tmp_path / "tables.yml", tables=REFLECT_X_TABLES)
    assert so.orientation_tables_fingerprint(
        so.read_orientation_tables(tmp_path / "tables.yml")
    ) == so.orientation_tables_fingerprint(REFLECT_X_TABLES)


# cells touching their own copy in a neighbouring tile

UNCHANGED_TABLES = {"QuarterTurns": [[0, 0, 0]], "Reflections": [[1, 1, 1]], "CellShifts": [[0, 0, 0]]}
REFLECT_X_TABLES = {
    "QuarterTurns": [[0, 0, 0], [0, 0, 0]],
    "Reflections": [[1, 1, 1], [-1, 1, 1]],
    "CellShifts": [[0, 0, 0], [0, 0, 0]],
}


@pytest.mark.parametrize("orientation_lock", [None, "cube"])
def test_unchanged_tiles_never_touch(orientation_lock):
    """
    Tiles that are all the box as it is are the box repeated periodically: no cell touches its own copy.
    """
    report = so.check_neighbouring_tiles(UNCHANGED_TABLES, 16, orientation_lock, extent=2)
    assert report.nr_neighbour_pairs == 3 * 4 * 5 * 5 and report.nr_reoriented_pairs == 0
    assert report.nr_touching_cells == 0


def test_reflected_neighbours_touch_on_their_face():
    """
    A tile reflected along x next to (along x) one that is not reflects the cells on their shared face onto
    themselves: all n^2 cells of the face touch their own copy. Neighbours along y or z, or reflected alike, do not
    touch.
    """
    from swiftlet.snapshot_lightcone import TILE_HASH_PRIMES

    n, extent = 8, 2
    with pytest.warns(Warning, match="cells clashing with .* their own replica"):
        report = so.check_neighbouring_tiles(REFLECT_X_TABLES, n, None, extent=extent)

    def reflected(tile):
        return (tile[0] * TILE_HASH_PRIMES[0] + tile[1] * TILE_HASH_PRIMES[1] + tile[2] * TILE_HASH_PRIMES[2]) % 2

    tiles = np.indices((2 * extent + 1,) * 3).reshape(3, -1).T - extent
    differing = [tuple(t) for t in tiles if t[0] < extent and reflected(t) != reflected(t + [1, 0, 0])]
    assert len(differing) > 0
    assert report.nr_touching_pairs == len(differing) and report.nr_touching_cells == n * n * len(differing)
    np.testing.assert_array_equal(
        report.touching["tile_b"] - report.touching["tile_a"], [[1, 0, 0]] * report.nr_touching_cells
    )
    # the cells on the x faces: i = 0 or i = n - 1
    i = report.touching["cell"] // (n * n)
    assert np.all((i == 0) | (i == n - 1))


@pytest.mark.parametrize("nr_cells_axis", [8, 32])
def test_cube_lock_touches_only_between_layers(nr_cells_axis):
    """
    With orientation_lock="cube" the tiles of a layer share one orientation, so only pairs on the faces between
    layers are oriented differently, and only they can touch.
    """
    report = so.check_neighbouring_tiles(
        so.generate_orientation_tables(seed=4), nr_cells_axis, "cube", extent=3, warn=False
    )
    assert 0 < report.nr_reoriented_pairs < report.nr_neighbour_pairs
    layer_a = np.max(np.abs(report.touching["tile_a"]), axis=1)
    layer_b = np.max(np.abs(report.touching["tile_b"]), axis=1)
    assert np.all(layer_a != layer_b)


def test_check_neighbouring_tiles_reads_a_table_file(tmp_path):
    filename = tmp_path / "tables.yaml"
    so.write_orientation_tables(filename, tables=REFLECT_X_TABLES)
    from_file = so.check_neighbouring_tiles(str(filename), 8, extent=2, warn=False)
    from_dict = so.check_neighbouring_tiles(REFLECT_X_TABLES, 8, extent=2, warn=False)
    assert from_file.nr_touching_cells == from_dict.nr_touching_cells > 0


def test_check_neighbouring_tiles_in_a_shell():
    """
    Given the box size and a shell, only touching copies whose cells overlap the shell are kept: a shell holding every
    tile keeps them all, a shell inside half a box length (the observer's tile, which touches nothing) or beyond every
    tile keeps none, and a shell in between keeps some.
    """
    n, boxsize, extent = 8, 800.0, 2
    everything = so.check_neighbouring_tiles(REFLECT_X_TABLES, n, None, extent=extent, warn=False)
    assert everything.nr_touching_cells > 0 and everything.shell is None

    def in_shell(shell):
        return so.check_neighbouring_tiles(
            REFLECT_X_TABLES, n, None, extent=extent, warn=False, boxsize=boxsize, shell=shell
        ).nr_touching_cells

    assert in_shell((0.0, 10.0 * boxsize)) == everything.nr_touching_cells
    assert in_shell((0.0, 0.2 * boxsize)) == 0
    assert in_shell((10.0 * boxsize, 11.0 * boxsize)) == 0
    assert 0 < in_shell((0.5 * boxsize, 1.5 * boxsize)) < everything.nr_touching_cells

    with pytest.raises(ValueError, match="boxsize"):
        so.check_neighbouring_tiles(REFLECT_X_TABLES, n, None, extent=extent, shell=(0.0, 1.0))


def test_check_neighbouring_tiles_rejects_sphere():
    with pytest.raises(ValueError, match="check_neighbouring_tiles takes orientation_lock None or 'cube'"):
        so.check_neighbouring_tiles(UNCHANGED_TABLES, 16, "sphere")


def min_copy_separation(tables, row_a, row_b, nr_cells_axis, same_tile=False):
    """
    Check that the smallest distance [box lengths] between the copies of a cell in a tile of row_a and any of its 26
    neighbouring tiles of row_b (and the same tile, if same_tile), between the cells' centres, with the cells moved as a
    lightcone moves them.
    """
    L = 1.0
    centres = (np.indices((nr_cells_axis,) * 3).reshape(3, -1).T + 0.5) * L / nr_cells_axis

    def placed(row):
        shift = so.cell_shifts_in_cells(tables["CellShifts"][row], nr_cells_axis) * (L / nr_cells_axis)
        return np.asarray(
            so.rotate_coords_cartesian(
                centres.copy(),
                tables["QuarterTurns"][row] * 90.0,
                reflections=tables["Reflections"][row].astype(float),
                periodic_shift=shift,
                sidelengths=np.full(3, L),
                degrees=True,
            )
        )

    neighbours = np.array([d for d in np.ndindex(3, 3, 3) if same_tile or d != (1, 1, 1)], dtype=float) - 1.0
    gaps = placed(row_b)[None, :, :] + neighbours[:, None, :] * L - placed(row_a)[None, :, :]
    return float(np.sqrt((gaps**2).sum(-1)).min())


def test_cube_quarter_spacing_keeps_copies_a_quarter_of_the_box_apart():
    """
    Check that cube_quarter_spacing uses quarter turns, reflections and shifts, starts with the unchanged box, and every
    two of its rows keep the copies of each cell in neighbouring tiles (face, edge and corner) at least L/4 apart, so
    with orientation_lock="cube" no cell is closer than L/4 to its own copy in the next layer, for any seed.
    """

    tables = so.default_orientation_tables("cube_quarter_spacing")
    n_rows = len(tables["QuarterTurns"])
    assert n_rows == 49  # correct number of rows

    # it has mirror images (an odd number of reflections) as well as rotations
    assert np.any(np.prod(tables["Reflections"], axis=1) == -1) and np.any(tables["QuarterTurns"] != 0)

    for name, value in (("QuarterTurns", 0), ("Reflections", 1), ("CellShifts", 0)):
        np.testing.assert_array_equal(tables[name][0], [value] * 3)

    closest = min(min_copy_separation(tables, a, b, 16) for a in range(n_rows) for b in range(a + 1, n_rows))
    assert closest >= 0.25 - 1e-9, closest

    # a table that does not keep them apart is caught. The default's first rows bring copies within a cell or two
    v2 = so.default_orientation_tables()
    assert min(min_copy_separation(v2, 0, b, 16) for b in range(1, 20)) < 0.25


def test_sphere_quarter_spacing_keeps_copies_a_quarter_of_the_box_apart():
    """
    Check sphere_quarter_spacing starts with the unchanged box, uses quarter turns, reflections and shifts, and every
    two of its rows keep the copies of each cell at least L/4 apart in the same tile as well as in neighbouring ones, as
    two layers meet inside the tiles crossing a sphere with orientation_lock="sphere".
    """

    tables = so.default_orientation_tables("sphere_quarter_spacing")
    n_rows = len(tables["QuarterTurns"])

    assert n_rows == 44  # correct number of rows

    for name, value in (("QuarterTurns", 0), ("Reflections", 1), ("CellShifts", 0)):
        np.testing.assert_array_equal(tables[name][0], [value] * 3)

    assert np.any(tables["QuarterTurns"] != 0) and np.any(tables["Reflections"] == -1)
    assert np.any(tables["CellShifts"] != 0)

    closest = min(
        min_copy_separation(tables, a, b, 16, same_tile=True) for a in range(n_rows) for b in range(a + 1, n_rows)
    )
    assert closest >= 0.25 - 1e-9, closest

    # cube_quarter_spacing keeps them apart only across the faces, edges and corners: in the same tile, which "sphere"
    # needs, some of its rows bring copies closer
    cube = so.default_orientation_tables("cube_quarter_spacing")
    n_cube = len(cube["QuarterTurns"])
    assert (
        min(min_copy_separation(cube, a, b, 16, same_tile=True) for a in range(n_cube) for b in range(a + 1, n_cube))
        < 0.25
    )


def test_numpy_and_numba_rotations_identical(monkeypatch):
    """
    Below numba_min_points the rotations use NumPy, written as the numba kernels are: the two give identical results,
    bit for bit, for every quarter turn, reflection and shift, including points on the faces, edges and corners.
    """
    pytest.importorskip("numba")
    rng = np.random.default_rng(0)
    corners = np.array(list(itertools.product(np.arange(0.0, 1001.0, 125.0), repeat=3)))
    coords = np.concatenate([rng.uniform(0, 1000, (2000, 3)), corners])

    for angles in itertools.product((0, 90, 180, 270), repeat=3):
        for reflections in ((1, 1, 1), (-1, 1, -1)):
            for shift in (None, (500.0, 125.0, 0.0)):
                kwargs = dict(reflections=reflections, order="xyz", degrees=True)

                if shift is not None:
                    kwargs.update(periodic_shift=shift, sidelengths=1000.0)

                with_numba = so.rotate_coords_cartesian(coords, angles, numba_min_points=0, **kwargs)

                with_numpy = so.rotate_coords_cartesian(coords, angles, numba_min_points=len(coords) + 1, **kwargs)

                np.testing.assert_array_equal(with_numpy, with_numba, err_msg=f"{angles}, {reflections}, {shift}")


# the observer position: the nearest cell corner, and the periodic shift of every tile that moves it to the observer


@pytest.mark.parametrize(
    "position, tile_shift, corner, shift",
    [
        pytest.param((330.0, 512.0, 760.0), None, (375.0, 500.0, 750.0), (1, 0, 6), id="nearest_corner"),
        pytest.param((62.5, 187.5, 312.5), None, (125.0, 250.0, 375.0), (3, 2, 1), id="cell_centres_go_up"),
        pytest.param((999.0, -1.0, 1062.5), None, (0.0, 0.0, 125.0), (4, 4, 3), id="wrapped_into_the_box"),
        pytest.param((500.0, 500.0, 500.0), None, (500.0, 500.0, 500.0), (0, 0, 0), id="box_centre"),
        pytest.param((330.0, 512.0, 760.0), (2, -1, 3), (375.0, 500.0, 750.0), (7, 1, 3), id="tile_own_shift"),
    ],
)
def test_observer_corner_and_shift(position, tile_shift, corner, shift):
    """
    Check that each axis the nearest corner is floor(p / d + 0.5) * d, wrapped into the box (cell centre goes to upper
    corner), and the shift [cells] is n/2 - corner / d less the observer's tile's own shift, modulo n.
    """
    got_corner, got_shift = so.observer_corner_and_shift(position, 1000.0, 8, tile_cell_shift=tile_shift)
    np.testing.assert_allclose(got_corner, corner)
    np.testing.assert_array_equal(got_shift, shift)
    assert got_shift.dtype.kind == "i"


def test_observer_corner_and_shift_errors():
    with pytest.raises(ValueError, match="observer_position"):
        so.observer_corner_and_shift((1.0, 2.0), 1000.0, 8)

    with pytest.raises(ValueError, match="observer_position"):
        so.observer_corner_and_shift((1.0, np.nan, 2.0), 1000.0, 8)

    with pytest.raises(ValueError, match="even"):
        so.observer_corner_and_shift((1.0, 2.0, 3.0), 1000.0, 7)


def shifted_tables(tables, shift_in_eighths):
    """The tables with a shift [eighths of the box] added to the cell shift of every row, wrapped into -3 to 4."""
    tables = so.check_orientation_tables(tables)
    shifts = np.mod(tables["CellShifts"] + np.asarray(shift_in_eighths) + 3, 8) - 3
    return {**tables, "CellShifts": shifts}


@pytest.mark.parametrize("nr_cells_axis", [16, pytest.param(32, marks=pytest.mark.slow)])
def test_tables_are_clash_free_with_an_observer_shift(nr_cells_axis):
    """
    Check that adding an observer's shift [cells] to every row is the same as adding it to the tables' own cell shifts
    and that with orientation_seed, the observer's tile's own shift for that seed is taken out of the shift first.
    """
    tables = clashing_tables()
    eighths = np.array([1, -2, 3])
    in_cells = eighths * (nr_cells_axis // 8)

    with_shift = so.tables_are_clash_free(tables, nr_cells_axis, observer_cell_shift=in_cells)
    assert with_shift == so.tables_are_clash_free(shifted_tables(tables, eighths), nr_cells_axis)

    # with a seed: the shift less the observer's tile's own shift (its row for the seed)
    seed = 3
    row = so._observer_tile_row(len(tables["QuarterTurns"]), seed)
    tile_shift = so.cell_shifts_in_cells(so.check_orientation_tables(tables)["CellShifts"][row], nr_cells_axis)

    assert so.tables_are_clash_free(
        tables, nr_cells_axis, observer_cell_shift=in_cells, orientation_seed=seed
    ) == so.tables_are_clash_free(tables, nr_cells_axis, observer_cell_shift=in_cells - tile_shift)

    # the unchanged box shifted alike everywhere is still the box repeated periodically
    assert so.tables_are_clash_free(UNCHANGED_TABLES, nr_cells_axis, observer_cell_shift=(1, 2, 3)) == 0

    with pytest.raises(ValueError, match="orientation_seed"):
        so.tables_are_clash_free(tables, nr_cells_axis, orientation_seed=seed)

    with pytest.raises(ValueError, match="observer_cell_shift"):
        so.tables_are_clash_free(tables, nr_cells_axis, observer_cell_shift=(1.5, 0, 0))


@pytest.mark.parametrize("orientation_lock", [None, "cube"])
def test_check_neighbouring_tiles_with_an_observer(orientation_lock):
    """
    Check that: check_neighbouring_tiles with an observer position (and the box size) is the check with the shift it
    gives,recorded in the report; the unchanged tables still never touch; giving both, or a position without the box
    size, is an error.
    """
    tables, n, seed = so.generate_orientation_tables(seed=4), 8, 5
    position = (330.0, 512.0, 760.0)
    row = so._observer_tile_row(len(tables["QuarterTurns"]), seed)
    tile_shift = so.cell_shifts_in_cells(tables["CellShifts"][row], n)
    _, shift = so.observer_corner_and_shift(position, 1000.0, n, tile_cell_shift=tile_shift)

    from_position = so.check_neighbouring_tiles(
        tables, n, orientation_lock, seed, extent=2, warn=False, boxsize=1000.0, observer_position=position
    )
    from_shift = so.check_neighbouring_tiles(
        tables, n, orientation_lock, seed, extent=2, warn=False, observer_cell_shift=shift
    )
    assert from_position.observer_cell_shift == tuple(int(k) for k in shift)

    for name in ("tile_a", "tile_b", "cell"):
        np.testing.assert_array_equal(from_position.touching[name], from_shift.touching[name])

    assert "observer shift" in from_position.summary()

    unchanged = so.check_neighbouring_tiles(
        UNCHANGED_TABLES, 16, orientation_lock, extent=2, warn=False, observer_cell_shift=(3, 5, 7)
    )

    assert unchanged.nr_touching_cells == 0

    with pytest.raises(ValueError, match="not both"):
        so.check_neighbouring_tiles(
            tables, n, orientation_lock, boxsize=1000.0, observer_position=position, observer_cell_shift=shift
        )

    with pytest.raises(ValueError, match="boxsize"):
        so.check_neighbouring_tiles(tables, n, orientation_lock, observer_position=position)
