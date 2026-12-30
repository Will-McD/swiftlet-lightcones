#!/bin/bash -l
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH -J beam_map_in_files
#SBATCH -o ./logs/beam_map_in_files.%j.out
#SBATCH -p cosma8
#SBATCH -A dp004
#SBATCH -t 06:00:00
########################

module purge
module load gnu_comp/14.1.0 openmpi/5.0.3
module load python/3.12.4

# CHANGE ALL PATHS AS NEEDED

# virtual environment made with venv_scripts/make_cosma_env.sh
source "/cosma/apps/dp004/${USER}/swiftlet_env/bin/activate"

# use the cores given to the job for the numba threads
export SWIFTLET_MAX_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg

mkdir -p ./logs

# a 5 deg square beam in 0.001 deg pixels (5000 x 5000), each shell split between 2 x 2 sub-regions
python3 -u ./examples/snapshot_beam_map_in_files.py \
    --box_res="L1000N0900" \
    --sim_name="HYDRO_FIDUCIAL" \
    --z_edges 0.0 0.05 0.1 \
    --side_deg=5.0 \
    --pixel_size_deg=0.001 \
    --nr_files 2 2 \
    --files_per_pass=1 \
    --output_dir="./example_outputs/beam_map_in_files"