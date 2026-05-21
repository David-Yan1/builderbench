#!/bin/bash
#SBATCH --job-name=crl-crtr-friend-4cube
#SBATCH --partition=pli-c
#SBATCH --account=pli
#SBATCH --qos=pli-high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --output=/scratch/gpfs/DANQIC/vedantbadoni/builderbench/logs/crl/crl-crtr-friend-4cube-%j.out
#SBATCH --error=/scratch/gpfs/DANQIC/vedantbadoni/builderbench/logs/crl/crl-crtr-friend-4cube-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=vedant.badoni@princeton.edu

export UV_CACHE_DIR=/scratch/gpfs/DANQIC/vedantbadoni/.uv_cache
export MUJOCO_GL=egl
cd /scratch/gpfs/DANQIC/vedantbadoni/builderbench

echo "Starting CRL-CRTR-friend (block-no_pd) on creative-4-task1"
echo "Job ID: $SLURM_JOB_ID, Node: $SLURMD_NODENAME, GPU: $CUDA_VISIBLE_DEVICES"

/scratch/gpfs/DANQIC/vedantbadoni/builderbench/uv_env/bin/python crl_crtr_friend.py \
    --env_id="creative-4-task1" \
    --num_timesteps=200_000_000 \
    --repetition_factor=12 \
    --hidden_dim=1024 \
    --num_blocks=8 \
    --entropy_cost=0.01 \
    --wandb_name_tag="crl-crtr-friend" \
    --wandb_entity="vbadoni-princeton-university" \
    --wandb_project_name="builderbench_crl_200mil" \
    --wandb_mode=offline \
    --track

echo "Job completed."
