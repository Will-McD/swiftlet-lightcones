#!/bin/bash -l
#
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=16
#SBATCH --cpus-per-task=8
#SBATCH -J shell_maps_mpi
#SBATCH -o ./logs/shell_maps_mpi.%j.out
#SBATCH -p cosma8
#SBATCH -A dp004
#SBATCH -t 06:00:00
########################

###############################################
#
# CHANGE AS NEEDED.
# This example is written to run on COSMA8,
# please update the paths for:
#   - the modules,
#   - the slurm job,
#   - virtual environment
#
###############################################

module purge
module load gnu_comp/14.1.0 openmpi/5.0.3
module load python/3.12.4

# virtual environment made with venv_scripts/make_cosma_env.sh
venv_name="/cosma/apps/dp004/${USER}/swiftlet_env"
source "${venv_name}/bin/activate"

# each MPI rank fills its part of the maps on its own cores: SLURM_CPUS_PER_TASK numba threads per rank
export SWIFTLET_MAX_THREADS=${SLURM_CPUS_PER_TASK}
export OMP_NUM_THREADS=1
export MPLBACKEND=Agg

mkdir -p ./logs

mpirun -- python3 -u -m mpi4py ./examples/snapshot_shell_maps_mpi.py \
    --box_res="L1000N0900" \
    --sim_name="HYDRO_FIDUCIAL" \
    --z_edges 0.075 0.1 0.125\
    --nside=2048 \
    --beam_nside=16384 \
    --side_deg=5.0 \
    --pixel_size_deg=0.002 \
    --output_dir="./example_outputs/shell_maps_mpi"