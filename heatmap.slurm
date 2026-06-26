#!/bin/bash
# parameters for slurm
#SBATCH -J heatmaps
#SBATCH -c 1                        # number of cores
#SBATCH --mem=16gb                  # Job memory request
#SBATCH --mail-type=END,FAIL        # email status changes (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --time=5-0:00:00            # time limit 1h
#SBATCH --output=output/output_heatmap.txt
#SBATCH --error=output/error_heatmap.txt 

# show actual node in output file, usefull for diagnostics
hostname 
 
# load all required software modules
# module load nvidia/cuda-10.1 
source ~/.venv/bin/activate

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export MKL_NUM_THREADS=$SLURM_CPUS_PER_TASK
export NUMEXPR_NUM_THREADS=$SLURM_CPUS_PER_TASK

# It's nice to have some information logged for debugging
echo "Gpu devices                 : "$CUDA_VISIBLE_DEVICES
echo "Starting worker: "

python3 heatmap.py