# SWIFTLET: SWIFT Lightcone Extension Tools

[![Build and test](https://github.com/Will-McD/swiftlet-lightcones/actions/workflows/build_and_test.yml/badge.svg)](https://github.com/Will-McD/swiftlet-lightcones/actions/workflows/build_and_test.yml)
[![Documentation Status](https://readthedocs.org/projects/swiftlet-lightcones/badge/?version=latest)](https://swiftlet-lightcones.readthedocs.io/en/latest/)
[![Version](https://img.shields.io/github/v/release/Will-McD/swiftlet-lightcones?include_prereleases&sort=semver&label=version)](https://github.com/Will-McD/swiftlet-lightcones/releases)
[![Python](https://img.shields.io/badge/python-3.10--3.14-blue)](https://github.com/Will-McD/swiftlet-lightcones/blob/main/.github/workflows/build_and_test.yml)
[![License](https://img.shields.io/github/license/Will-McD/swiftlet-lightcones)](https://github.com/Will-McD/swiftlet-lightcones/blob/main/LICENSE)
[![codecov](https://codecov.io/github/Will-McD/swiftlet-lightcones/graph/badge.svg?token=9BHV4KKQMN)](https://codecov.io/github/Will-McD/swiftlet-lightcones)

SWIFTLET builds custom lightcones from the snapshots and SOAP halo catalogues of [SWIFT](https://swift.strw.leidenuniv.nl/docs/index.html) cosmological simulations.

**📖 Documentation: <https://swiftlet-lightcones.readthedocs.io>**

- **Lightcones from snapshots**: all-sky lightcones or pencil beams of particles, filled from the snapshot closest in redshift at each distance, reading only the SWIFT cells inside the lightcone.
- **Halo lightcones** from SOAP catalogues, written in the format of LightconeIO's halo lightcones.
- **Control over repeated structures**: re-oriented copies of the snapshot box, orientation locks and seeds, and checks for close repeats before anything is read.
- **Projections, HEALPix maps and halo masks** of snapshot lightcones and of FLAMINGO's lightcones.


## Installation

```bash
git clone https://github.com/Will-McD/swiftlet-lightcones.git
bash swiftlet-lightcones/venv_scripts/make_venv.sh /path/to/environment   # a new environment with everything
source /path/to/environment/bin/activate
```

Or, into an environment you already have:

```bash
cd swiftlet-lightcones
pip install -e ".[mpi, all]" # the package with MPI and the requirements of the examples and tests
swiftlet-configure           # downloads the FLAMINGO shell redshift files and sets the environment variables
```

MPI is optional: leave out `mpi` to build lightcones in serial only. On COSMA, use `venv_scripts/make_cosma_env.sh`
instead, which uses COSMA's MPI builds of mpi4py and h5py. See the
[installation guide](https://swiftlet-lightcones.readthedocs.io/en/latest/installation.html) for MPI support, the number
of threads and the optional data files.

## Quick example

A pencil beam of gas particles, 2.5° in radius, out to redshift 0.3, from FLAMINGO L1_m10, read from FLAMINGO's
hdfstream server (no data on disk needed, only access to `dataweb.cosma.dur.ac.uk`):

```python
import hdfstream
from swiftlet import Simulation, SnapshotBeam

remote_dir = hdfstream.open("cosma", "/FLAMINGO")
sim = Simulation.from_label("L1000N0900", "L1_m10", remote=remote_dir)  # on disk: ("L1000N0900", "HYDRO_FIDUCIAL")
beam = SnapshotBeam(simulation=sim, beam_vector=(0, 0, 1), ang_radius_deg=2.5)

particles = beam.place_snapshot_particles_in_shell(
    lightcone_redshift_range=(0.05, 0.3),
    property_names=["Masses", "Temperatures"],
    particle_types=["PartType0"],
)
gas = particles["PartType0"]  # Coordinates, ExpansionFactors, SnapshotNumber, Masses, Temperatures, ...
```

The [quick start](https://swiftlet-lightcones.readthedocs.io/en/latest/quickstart.html) continues with halo lightcones and projections.

## Documentation

| | |
|---|---|
| [Quick start](https://swiftlet-lightcones.readthedocs.io/en/latest/quickstart.html) | build a beam of particles and haloes |
| [User guide](https://swiftlet-lightcones.readthedocs.io/en/latest/user_guide/index.html) | how lightcones are built, tile orientations and locks, repeated structures, simulations and suites, projections |
| [Examples](https://swiftlet-lightcones.readthedocs.io/en/latest/examples.html) | the scripts in [`examples/`](https://github.com/Will-McD/swiftlet-lightcones/tree/main/examples) |
| [API reference](https://swiftlet-lightcones.readthedocs.io/en/latest/api/index.html) | every public class and function |
| [Tests](https://swiftlet-lightcones.readthedocs.io/en/latest/tests/index.html) | what the test suite checks, and the developer tools |
| [Glossary](https://swiftlet-lightcones.readthedocs.io/en/latest/glossary.html) | the terms used in the docs: tiles, layers, cells, shells, close repeats and more |

<details>
<summary>

## Tests

</summary>



The tests need no simulation data: they write small fake snapshots and SOAP catalogues each time they run.

```bash
pip install -e ".[test]"
python -m pytest tests
```

See [Tests](https://swiftlet-lightcones.readthedocs.io/en/latest/tests/test_summary.html) for what each test file checks
and how to run the MPI tests.


</details>

<details>
<summary>

## Contributing

</summary>

Contributions are welcome as pull requests; please read
[CONTRIBUTING.md](https://github.com/Will-McD/swiftlet-lightcones/blob/main/CONTRIBUTING.md) first. The documentation is
in [`docs/`](https://github.com/Will-McD/swiftlet-lightcones/tree/main/docs) and is built by Read the Docs from this
repository.

</details>

<details>
<summary>

## Use of AI

</summary>

We acknowledge the assistance of AI (Claude Code, Anthropic 2026) in writing (and formatting) the documentation (the
docstrings, the pages in `docs/` and this `README.md`), the test suite (`tests/`), the general set-up scripts
(`swiftlet/threads.py`, `swiftlet/config.py` and `swiftlet/__init__.py`), the diagram examples (`examples/diagrams/`)
and the placement examples (`examples/snapshot_beam_halo_placement.py`, `examples/snapshot_beam_particle_placement.py`
and `examples/snapshot_number_density_comparison.py`).
All use of AI was supervised and any contribution to this module was first vetted by humans.

</details>

<details>
<summary>

## License

</summary>

SWIFTLET is free software, you can redistribute and/or modify it under the terms of the GNU General Public License as
published by the Free Software Foundation, version 3 or later of the License, See [LICENSE](https://github.com/Will-McD/swiftlet-lightcones/blob/main/LICENSE).


</details>
