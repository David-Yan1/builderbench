#!/bin/bash
#SBATCH --job-name=ppo-pd-dur10-8cube-700steps
#SBATCH --partition=pli-c
#SBATCH --account=pli
#SBATCH --qos=pli-high
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --gres=gpu:1
#SBATCH --time=05:00:00
#SBATCH --output=/scratch/gpfs/DANQIC/vedantbadoni/builderbench/logs/ppo-pd-dur10-8cube-700steps-%j.out
#SBATCH --error=/scratch/gpfs/DANQIC/vedantbadoni/builderbench/logs/ppo-pd-dur10-8cube-700steps-%j.err
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=vedant.badoni@princeton.edu

export UV_CACHE_DIR=/scratch/gpfs/DANQIC/vedantbadoni/.uv_cache
export MUJOCO_GL=egl

cd /scratch/gpfs/DANQIC/vedantbadoni/builderbench

echo "Starting PPO-PD (duration=10, episode_length=700) on creative-8-task1"
echo "Job ID: $SLURM_JOB_ID, Node: $SLURMD_NODENAME, GPU: $CUDA_VISIBLE_DEVICES"

/scratch/gpfs/DANQIC/vedantbadoni/builderbench/uv_env/bin/python ppo_pd.py \
    --env_id="creative-8-task1" \
    --num_timesteps=100_000_000 \
    --pd_duration=10 \
    --env_episode_length=700 \
    --wandb_name_tag="pd-dur10-ep700steps" \
    --wandb_entity="vbadoni-princeton-university" \
    --wandb_mode=offline \
    --track

echo "Job completed."
