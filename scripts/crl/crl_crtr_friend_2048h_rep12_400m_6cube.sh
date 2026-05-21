#!/bin/bash
#SBATCH --job-name=crl-crtr-friend-2048h-rep12-400m-6cube
#SBATCH --partition=pli-c
#SBATCH --account=pli
#SBATCH --qos=pli-high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=48:00:00
#SBATCH --output=/scratch/gpfs/DANQIC/vedantbadoni/builderbench/logs/crl/crl-crtr-friend-2048h-rep12-400m-6cube-%j.out
#SBATCH --error=/scratch/gpfs/DANQIC/vedantbadoni/builderbench/logs/crl/crl-crtr-friend-2048h-rep12-400m-6cube-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=vedant.badoni@princeton.edu

export UV_CACHE_DIR=/scratch/gpfs/DANQIC/vedantbadoni/.uv_cache
export MUJOCO_GL=egl
cd /scratch/gpfs/DANQIC/vedantbadoni/builderbench

echo "Starting CRL-CRTR friend 2048h rep12 400M 6-cube (2048h/8b, PDWrapper, fixed ent=0.01)"
echo "Job ID: $SLURM_JOB_ID, Node: $SLURMD_NODENAME, GPU: $CUDA_VISIBLE_DEVICES"

/scratch/gpfs/DANQIC/vedantbadoni/builderbench/uv_env/bin/python crl_crtr_friend.py \
    --env_id="creative-6-task1" \
    --num_timesteps=400_000_000 \
    --repetition_factor=12 \
    --hidden_dim=2048 \
    --num_blocks=8 \
    --entropy_cost=0.01 \
    --pd_duration=5 \
    --wandb_name_tag="crl-crtr-friend-2048h-rep12-400m" \
    --wandb_entity="vbadoni-princeton-university" \
    --wandb_project_name="builderbench_crl_200mil" \
    --wandb_mode=offline \
    --track

echo "Job completed."
