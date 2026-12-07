#!/bin/env python
"""
Run the Python code blocks of the documentation as tests, with Sybil.

The blocks of each page run in order, sharing their names, in a new temporary directory. Small fake simulations are
used (fake_simulations.py) and hdfstream.open gives a
stand-in for the hdfstream server reading the same fake files (FakeRemoteDirectory of tests/read_counter.py).
"""

import importlib.util
import os
import sys
from pathlib import Path
import pytest
from sybil import Sybil
from sybil.parsers.rest import PythonCodeBlockParser, SkipParser

# Set before anything imports healpy, unless set already
os.environ.setdefault("OMP_NUM_THREADS", "4")

DOCS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(DOCS_DIR))
sys.path.insert(0, str(DOCS_DIR.parent / "tests"))

from fake_simulations import write_fake_simulations  # noqa: E402

# figures are saved, not shown
os.environ.setdefault("MPLBACKEND", "Agg")

HAVE_MPI = all(importlib.util.find_spec(name) is not None for name in ("mpi4py", "virgo"))


@pytest.fixture(scope="session")
def fake_simulations(tmp_path_factory):
    """
    Write the fake simulations, and point the suites and hdfstream.open at them.

    Returns {suite name: its directory}.
    """
    suite_dirs = write_fake_simulations(tmp_path_factory.mktemp("simulations"))
    patch = pytest.MonkeyPatch()
    patch.setenv("SWIFTLET_FLAMINGO_DIR", str(suite_dirs["flamingo"]))
    patch.setenv("SWIFTLET_COLIBRE_DIR", str(suite_dirs["colibre"]))

    import hdfstream
    from read_counter import FakeRemoteDirectory

    # the FLAMINGO directory on the server holds the boxes, {box_res}/{sim_name}, as the fake FLAMINGO directory does
    patch.setattr(hdfstream, "open", lambda server, path, *args, **kwargs: FakeRemoteDirectory(suite_dirs["flamingo"]))
    yield suite_dirs
    patch.undo()


@pytest.fixture(scope="module")
def page_directory(tmp_path_factory):
    """
    Run the blocks of a page in a new directory, and undo the environment variables they set.

    Returns the directory.
    """
    from swiftlet.simulation_suites import SUITES

    directory = tmp_path_factory.mktemp("page")
    cwd, environ, suites = os.getcwd(), dict(os.environ), dict(SUITES)
    os.chdir(directory)
    os.environ["HOME"] = str(directory)

    yield directory

    os.chdir(cwd)
    os.environ.clear()
    os.environ.update(environ)
    SUITES.clear()
    SUITES.update(suites)  # update the suites for the new ones added in the docs code block


def setup(namespace):
    """Names the skip conditions of the pages can use."""
    namespace["HAVE_MPI"] = HAVE_MPI


pytest_collect_file = Sybil(
    parsers=[PythonCodeBlockParser(), SkipParser()],
    patterns=["*.rst"],
    excludes=["api/generated/*"],
    fixtures=["fake_simulations", "page_directory"],
    setup=setup,
).pytest()
