#!/bin/bash -l
#
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH -J partial_healpix_map
#SBATCH -o ./logs/partial_healpix_map.%j.out
#SBATCH -p cosma8
#SBATCH -A dp004
#SBATCH -t 03:00:00
########################

module purge
module load gnu_comp/14.1.0 openmpi/5.0.3
module load python/3.12.4

# CHANGE ALL PATHS AS NEEDED

# virtual environment made with venv_scripts/make_cosma_env.sh
source "/cosma/apps/dp004/${USER}/swiftlet_env/bin/activate"

export SWIFTLET_MAX_THREADS=${SLURM_CPUS_PER_TASK}
export MPLBACKEND=Agg

mkdir -p ./logs

# two circular beams of 1 deg radius side by side, on partial HEALPix maps of nside 8192
python3 -u ./examples/snapshot_partial_healpix_map.py \
    --box_res="L1000N1800" \
    --sim_name="HYDRO_FIDUCIAL" \
    --zmin=0.0 \
    --zmax=0.1 \
    --nside=8192 \
    --radius_deg=1.0 \
    --separation_deg=2.1 \
    --output_dir="./example_outputs/partial_healpix_map"
