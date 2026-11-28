#!/bin/bash
#
# Make a virtual environment for SWIFTLET, with the package, all the dependencies of the
# package, examples and tests, MPI support (mpi4py and virgodc), and the FLAMINGO lightcone
# shell redshift files.
#
# Run from anywhere, optionally giving the path of the environment to make:
#   bash venv_scripts/make_venv.sh [/path/to/environment]
#

set -e

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

# path of the new environment
venv_name="${1:-${repo_dir}/swiftlet_env}"

# create the environment and activate it
python3 -m venv "${venv_name}"
source "${venv_name}/bin/activate"
python -m pip install --upgrade pip


# mpi4py from PyPI needs an MPI library at run time: if the system has none, install MPICH into the environment
if ! command -v mpiexec > /dev/null; then
    pip install mpich
fi

# install ExtraSWIFTLightcones in editable mode, with MPI support and the dependencies of the examples and tests
pip install -e "${repo_dir}[mpi,all]"


# download the shell redshift files into the environment, and export their paths when it is activated
swiftlet-configure

echo "Made ${venv_name}"