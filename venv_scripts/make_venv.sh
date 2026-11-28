#!/bin/bash
#
# Make a virtual environment for SWIFTLET, with the package, all the dependencies of the
# package, examples and tests, MPI support (mpi4py and virgodc), and the FLAMINGO lightcone
# shell redshift files.
#
# Run from anywhere, optionally giving the path of the environment to make:
#   bash venv_scripts/make_venv.sh [/path/to/environment]
#
# The environment uses python3, or the Python given by PYTHON, e.g. for Python 3.12:
#   PYTHON=python3.12 bash venv_scripts/make_venv.sh [/path/to/environment]

set -e

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# path of the new environment
venv_name="${1:-${repo_dir}/swiftlet_env}"

# the Python version to make the environment with
python="${PYTHON:-python3}"
if ! command -v "${python}" > /dev/null; then
    echo "Error: ${python} not found, give the Python version to use, e.g. PYTHON=python3.12" >&2
    exit 1
fi

# the newest Python that healpy, h5py and mpi4py publish wheels for: with a newer one, pip builds them from source,
# which can install a healpy that then can't find its libraries (e.g. libsharp.so) when it is imported
newest_with_wheels="3.14"
newer_than_wheels() {
    "$1" -c "import sys; sys.exit(sys.version_info[:2] <= tuple(map(int, '${newest_with_wheels}'.split('.'))))"
}
if newer_than_wheels "${python}"; then
    echo "Warning: $("${python}" --version) is newer than Python ${newest_with_wheels}, the newest that healpy, h5py" \
         "and mpi4py publish wheels for, so pip will build them from source. If importing SWIFTLET fails, make" \
         "the environment with an older Python, e.g. PYTHON=python3.12" >&2
fi

# create the environment and activate it
"${python}" -m venv "${venv_name}"
source "${venv_name}/bin/activate"
python -m pip install --upgrade pip



# install ExtraSWIFTLightcones in editable mode, with MPI support and the dependencies of the examples and tests
pip install -e "${repo_dir}[mpi,all]"

# mpi4py from PyPI needs an MPI library at run time: if the system has none, install MPICH into the environment
if ! command -v mpiexec > /dev/null; then
    pip install mpich
fi

# check that the package and its compiled dependencies load, so a broken build fails 
if ! python -c "import swiftlet.snapshot_lightcone, healpy, h5py; from mpi4py import MPI"; then
    echo "Error: SWIFTLET or one of its dependencies can't be imported in ${venv_name} (see the error above)" >&2
    if newer_than_wheels python; then
        echo "$(python --version) is newer than Python ${newest_with_wheels}: make the environment again with an" \
             "older version of Python, e.g. PYTHON=python3.12 bash ${BASH_SOURCE[0]} ${venv_name}" >&2
    fi
    exit 1
fi


# download the shell redshift files into the environment, and export their paths when it is activated
swiftlet-configure

echo "Made ${venv_name}"