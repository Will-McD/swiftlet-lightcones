#!/bin/env python
"""
Tests for the modules top level: public names are imported when first used, and importing the
module doesn't import the modules that need MPI.
"""

import importlib
import importlib.util
import subprocess
import os
import sys
import pytest
import swiftlet as esl
from swiftlet import mpi_support


def test_import_does_not_load_submodules():
    # in a new interpreter, so modules imported by other tests don't count
    code = "import sys, swiftlet; print(sorted(m for m in sys.modules if m.startswith('swiftlet.')))"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout
    assert out.strip() == "[]"


def test_serial_use_does_not_import_mpi():
    # In a new interpreter, outside any MPI launcher test that the modules that build lightcones do not import mpi4py
    # or virgo
    code = (
        "import sys, swiftlet.snapshot_lightcone, swiftlet.soap_reader, swiftlet.repeat_check, "
        "swiftlet.hdf5stream_reader, swiftlet.mpi_support as m; "
        "print(m.world_comm(), m.world_rank(), sorted(n for n in ('mpi4py', 'virgo') if n in sys.modules))"
    )
    env = {k: v for k, v in os.environ.items() if k not in mpi_support.MPI_LAUNCHER_VARIABLES}
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, env=env).stdout
    assert out.strip() == "None 0 []"


def test_missing_mpi_names_the_extra(monkeypatch):
    # with mpi4py and virgo not importable.
    for name in ("mpi4py", "mpi4py.MPI", "virgo", "virgo.mpi", "virgo.mpi.parallel_hdf5", "virgo.mpi.parallel_sort"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(ImportError, match=r"swiftlet-lightcones\[mpi\]"):
        mpi_support.import_mpi()
    with pytest.raises(ImportError, match=r"swiftlet-lightcones\[mpi\]"):
        mpi_support.import_virgo_mpi()


# modules that need mpi4py and virgodc to import
MPI_MODULES = {"mask_haloes"}
HAVE_MPI_EXTRA = all(importlib.util.find_spec(name) is not None for name in ("mpi4py", "virgo"))


@pytest.mark.parametrize("name", esl.__all__)
def test_public_names(name):
    if esl._PUBLIC_NAMES[name] in MPI_MODULES and not HAVE_MPI_EXTRA:
        pytest.skip("needs mpi4py and virgodc")
    module = importlib.import_module(f"swiftlet.{esl._PUBLIC_NAMES[name]}")
    assert getattr(esl, name) is getattr(module, name)


def test_submodules_and_dir():
    assert esl.config is importlib.import_module("swiftlet.config")
    assert {"SnapshotBeam", "BeamProjection", "config", "__version__"} <= set(dir(esl))
    with pytest.raises(AttributeError, match="no attribute 'not_a_name'"):
        esl.not_a_name
