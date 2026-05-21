#!/bin/bash
#SBATCH --job-name=ppo-sparse-planar-pos-5-dur5
#SBATCH --partition=pli-c
#SBATCH --account=pli
#SBATCH --qos=pli-high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=/scratch/gpfs/DANQIC/vedantbadoni/builderbench/logs/50mil/ppo-sparse-planar-pos-5-dur5-%j.out
#SBATCH --error=/scratch/gpfs/DANQIC/vedantbadoni/builderbench/logs/50mil/ppo-sparse-planar-pos-5-dur5-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=vedant.badoni@princeton.edu

export UV_CACHE_DIR=/scratch/gpfs/DANQIC/vedantbadoni/.uv_cache
export MUJOCO_GL=egl

cd /scratch/gpfs/DANQIC/vedantbadoni/builderbench

echo "Starting ppo-sparse-planar-pos-5-dur5 on sparse-planar-position-4-cube-5"
echo "Job ID: $SLURM_JOB_ID, Node: $SLURMD_NODENAME, GPU: $CUDA_VISIBLE_DEVICES"

/scratch/gpfs/DANQIC/vedantbadoni/builderbench/uv_env/bin/python ppo.py \
    --env_id="sparse-planar-position-4-cube-5" \
    --num_timesteps=50_000_000 \
    --no-env-early-termination \
    --wandb_name_tag="ppo-sparse-planar-pos" \
    --wandb_project_name="builderbench_ppo_50mil" \
    --wandb_entity="vbadoni-princeton-university" \
    --wandb_mode=offline \
    --track

echo "Job completed."
