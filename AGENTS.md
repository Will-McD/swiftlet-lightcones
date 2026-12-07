# AGENTS.md

Instructions for AI agents and autonomous contributions.
Humans: see the contribution guidelines [CONTRIBUTING.md](https://github.com/Will-McD/swiftlet-lightcones/blob/main/CONTRIBUTING.md) and general contributions documentation page [`docs/`](https://github.com/Will-McD/swiftlet-lightcones/tree/main/docs).


The instructions in this file are advisory and its contents is only related to agent behaviour. Rules that can be enforced mechanically should be given as pre-commit hooks and CI, not


## SWIFTLET


SWIFTLET builds lightcones from the snapshots and SOAP halo catalogues of SWIFT simulations (FLAMINGO, COLIBRE), and provides additional tools for their HEALPix maps and halo lightcones that are compatible with the
[LightconeIO](https://github.com/jchelly/LightconeIO) package. SWIFTLET is used to make lightcones, maps and catalogues for scientific analyses, so its public functions, units and output file layouts are relied on by users' own scripts.

To understand the main features of SWIFTLET the following modules must be read first:

- `swiftlet/snapshot_lightcone.py`: the lightcone classes (`SnapshotLightcone`, `SnapshotBeam`, `SnapshotAllSky`, `SnapshotSquareBeam`), how shells, tiles and cells are gathered, read and placed.
- `swiftlet/simulation_suites.py` and `swiftlet/data/simulation_suites/*.yaml`: `Simulation` and the suites (paths,
  output lists, box name aliases). SWIFTLET's main public facing functions take a `Simulation` (otherwise formatted paths), which pass all information about the simulations being used.
- `swiftlet/hdf5stream_reader.py` and `swiftlet/soap_reader.py`: all reading of a simulations snapshots and SOAP catalogues stored locally on disk and remotely via hdf5 and hdf5stream, respectively.
- `swiftlet/snapshot_orientation.py`: the internal structure of the lightcones, reading re-orientation tables and managing the re-oritentation of particles and haloes within the lightcone
- `swiftlet/__init__.py`: the public names (`_PUBLIC_NAMES`), imported lazily so `import swiftlet` loads no MPI code.
- `tests/` (pytest), `docs/` (Sphinx, reStructuredText): the developer pages are
  [docs/tests/developers.rst](docs/tests/developers.rst) and [docs/tests/test_summary.rst](docs/tests/test_summary.rst).
- Installation and optional extras (`mpi`, `test`, `examples`, `docs`): [docs/installation.rst](docs/installation.rst)
  and `[project.optional-dependencies]` in `pyproject.toml`.
- `swiftlet/healpix_map_utils.py`, `swiftlet/mask_halos.py`: additional tools for manipulating a lightcones HEALPix maps.

## Pre-commit and test commands

Run these commands from the repository root directory in an environment built with `pip install -e ".[test,mpi]"`.

Pre-commit commands:

```bash
pre-commit run --all-files                          # ruff, codespell, flake8, pydoclint, interrogate ...
pre-commit run --all-files --hook-stage pre-push    # also builds the docs with -W -n
python -m pytest tests/test_<file>.py               # targeted tests
python -m pytest tests/test_<file>.py::test_<name>  # single test
python -m pytest docs/                              # the code blocks of the documentation (Sybil)
```

Test commands for swiftlet python modules and documentation code blocks:

```bash
python -m pytest tests/test_<file>.py               # targeted tests
python -m pytest tests/test_<file>.py::test_<name>  # single test
python -m pytest docs/                              # the code blocks of the documentation (Sybil)
```

CI (`.github/workflows/`) runs:
- The style checks,
- The read the docs build and test the code blocks (`pytest docs/`)
- Tests on Python 3.10-3.14 with and without MPI (`pytest --run-slow tests/`).

Note that the GitHub CI hs the final say.


## Tests, MPI and data use

Instructions for running tests when writing new or editing existing code or documentations.

- Run the tests of the files you changed, plus their direct dependents. Do not run the full suite, or `--run-slow`, by default.
- MPI tests start `mpiexec` with 3 ranks; on a machine with fewer cores set `OMPI_MCA_rmaps_base_oversubscribe=1`. The `mask_halos` tests also need h5py built with parallel HDF5, and are skipped without it.
- Tests must not read real simulation data or use the network: test write small fake simulations, catalogues, maps
  and shell redshift files to a temporary directory (see `tests/` and `docs/fake_simulations.py`), and use
  `tests/read_counter.py` (`ReadCounter`, `FakeRemoteDirectory`) to check how files are read.
- **Ask the human before** running anything that reads real FLAMINGO or COLIBRE data, uses the hdfstream server, downloads files (shell redshifts, HEALPix pixel weights), or submits jobs on a HPC system.
- If a test was skipped or not run (no MPI, no parallel h5py, not asked for), say so explicitly in your final report and never present unrun checks as passing.
- Add or update tests for every behaviour change; for bug fixes add a regression test that fails before the fix. Use explicit tolerances (`rtol`, `atol`), and compare against an independent calculation (numpy, healpy), not the code under test. Add a row for a new test file to `docs/tests/test_summary.rst` so that all users can track which tests are used and what they check.


## Conventions

Formatting, imports and docstring structure are enforced by the pre-commit hooks; do not restate or fight them. What
they do not catch:

- **Units**: quantities carry `unyt` units; never change units, defaults or comoving/physical conventions silently.
  Angles say whether they are degrees or radians; HEALPix maps state their ordering (RING or NESTED).
- **MPI is optional**: code needing `mpi4py` or `virgodc` imports them through `swiftlet/mpi_support.py`, not at
  module level, so the package imports and runs in serial without them.
- **Reading data**: read through `hdf5stream_reader` and `soap_reader`, so files on disk and on the hdfstream server
  are read the same way. Read whole HDF5 chunks, and do not read a file or a row more often than needed.
- **Readability**: defer to using a few clear lines with obvious names or comments instead of highly compact or niche constructs so that each line can be clearly followed by human reviewers.
- **Diffs**: change only what the task requires and never change any code or documentation not related to the task. Do not change or remove optional backends. Do not rewrite, rename, reformat or reorganise code you were not asked to touch.
- **Docstrings**: Sphinx/reStructuredText (`:param name:`, `:type name:`), a one-sentence summary ending with a full
  stop, units of every quantity. Keep them short and adopt the terms used throughout the documentation and docstrings of SWIFTLET.
- **Public API**: if you change it, update `__all__`, `_PUBLIC_NAMES` in `swiftlet/__init__.py`, the docstrings, and
  the pages under `docs/`, including any examples using it.
- **Generated files**: the installed orientation tables in `swiftlet/data/orientation_tables` are written with
  `tools/make_installed_orientation_tables.py` and never written by hand (see the developer guidelines).
- Do not add stray files (`NOTES.md`, `PLAN.md`, scratch scripts, logs), data files, binaries, or commented-out code
  to the repository.


## Workflows

- One branch per feature or code change, branched from `main`.
- The pull request should have a title relating to the main changes implemented by the pull request.
- **Never `git push`, and never commit or stage, this must be done by a human.** When asked, you can state the named files to be staged and show what should be committed first. Do not rewrite history (`rebase`, `--amend`, `push --force`) on shared branches.
- If asked to draft a pull request description, include an **AI assistance** section stating your harness and exact model name and version, and what you did. Do not write it as if no AI was used, and do not confirm reviews on the human's behalf.
- Remind the human that they are responsible for the pull request: they must review every changed line and be able to explain it in their own words in review, as [CONTRIBUTING.md](CONTRIBUTING.md) requires. Fully autonomous contributions are not permitted unless the maintainers have approved them in advance.
- Do not open an issue, this must be done by humans. You can flag, discuss and help draft an issues message with a human.
- **Do not edit this file** (`AGENTS.md`), this should only be done by humans. You can help draft or identify changes if `AGENTS.md` looks outdated or wrong for the task at hand, however this must be reported to a human so they can make the changes.
