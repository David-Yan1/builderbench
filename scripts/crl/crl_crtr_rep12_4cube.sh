#!/bin/bash
#SBATCH --job-name=crl-crtr-rep12-4cube
#SBATCH --partition=pli-c
#SBATCH --account=pli
#SBATCH --qos=pli-high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=03:00:00
#SBATCH --output=/scratch/gpfs/DANQIC/vedantbadoni/builderbench/logs/crl/crl-crtr-rep12-4cube-%j.out
#SBATCH --error=/scratch/gpfs/DANQIC/vedantbadoni/builderbench/logs/crl/crl-crtr-rep12-4cube-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=vedant.badoni@princeton.edu

export UV_CACHE_DIR=/scratch/gpfs/DANQIC/vedantbadoni/.uv_cache
export MUJOCO_GL=egl

cd /scratch/gpfs/DANQIC/vedantbadoni/builderbench

echo "Starting CRL-CRTR rep12 on creative-4-task1"
echo "Job ID: $SLURM_JOB_ID, Node: $SLURMD_NODENAME, GPU: $CUDA_VISIBLE_DEVICES"

/scratch/gpfs/DANQIC/vedantbadoni/builderbench/uv_env/bin/python crl_crtr.py \
    --env_id="creative-4-task1" \
    --num_timesteps=50_000_000 \
    --pd_duration=5 \
    --repetition_factor=12 \
    --wandb_name_tag="crl-crtr-rep12" \
    --wandb_entity="vbadoni-princeton-university" \
    --wandb_project_name="builderbench_crl_50mil" \
    --wandb_mode=offline \
    --track

echo "Job completed."
