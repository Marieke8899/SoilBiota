#!/bin/bash
# parameters for slurm
#SBATCH -J testrun
#SBATCH -c 4                          # number of cores
#SBATCH --gres=gpu:0                  # number of gpus 1, remove if you don't use gpu's
#SBATCH --mem=128gb                     # Job memory request
#SBATCH --mail-type=END,FAIL          # email status changes (NONE, BEGIN, END, FAIL, ALL)
#SBATCH --time=5-0:00:00                # time limit 1h
#SBATCH --output=output/output_%a.txt
#SBATCH --error=output/error_%a.txt 
#SBATCH --array=1-1%5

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
 
# Run the job -- make sure that it terminates itself before time is up
# ./gpu_burn 60  # if your cluster has GPU

CONFIG=$(sed -n "${SLURM_ARRAY_TASK_ID}p" configs.txt)
echo "Running config: $CONFIG"

python3 main.py $CONFIG