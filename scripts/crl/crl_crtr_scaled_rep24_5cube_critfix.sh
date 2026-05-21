#!/bin/bash
#SBATCH --job-name=crl-crtr-rep24-5cube-critfix
#SBATCH --partition=pli-c
#SBATCH --account=pli
#SBATCH --qos=pli-high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=24:00:00
#SBATCH --output=/scratch/gpfs/DANQIC/vedantbadoni/builderbench/logs/crl/crl-crtr-rep24-scaled-5cube-critfix-%j.out
#SBATCH --error=/scratch/gpfs/DANQIC/vedantbadoni/builderbench/logs/crl/crl-crtr-rep24-scaled-5cube-critfix-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=vedant.badoni@princeton.edu

export UV_CACHE_DIR=/scratch/gpfs/DANQIC/vedantbadoni/.uv_cache
export MUJOCO_GL=egl

cd /scratch/gpfs/DANQIC/vedantbadoni/builderbench

echo "Starting CRL-CRTR scaled rep24 5-cube (critic residual fix)"
echo "Job ID: $SLURM_JOB_ID, Node: $SLURMD_NODENAME, GPU: $CUDA_VISIBLE_DEVICES"

/scratch/gpfs/DANQIC/vedantbadoni/builderbench/uv_env/bin/python crl_crtr_scaled.py \
    --env_id="creative-5-task1" \
    --num_timesteps=200_000_000 \
    --pd_duration=5 \
    --repetition_factor=24 \
    --entropy_cost=0.1 \
    --entropy_cost_final=0.001 \
    --wandb_name_tag="crl-crtr-rep24-scaled-critfix" \
    --wandb_entity="vbadoni-princeton-university" \
    --wandb_project_name="builderbench_crl_200mil" \
    --wandb_mode=offline \
    --track

echo "Job completed."
