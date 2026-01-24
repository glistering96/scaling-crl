#!/bin/bash
# Quick TSP Training Test
# Tests basic training functionality and estimated VRAM usage

echo "Running TSP training test..."
echo "Configuration: TSP-20, 128 envs, batch=128, depth=8"
echo ""

uv run train.py \
  --env_id tsp_20 \
  --eval_env_id tsp_20 \
  --num_epochs 2 \
  --total_env_steps 1000000 \
  --num_envs 128 \
  --batch_size 128 \
  --critic_depth 8 \
  --actor_depth 8 \
  --actor_skip_connections 2 \
  --critic_skip_connections 2 \
  --critic_network_width 256 \
  --actor_network_width 256 \
  --episode_length 20 \
  --vis_length 100 \
  --track \
  --wandb_mode offline \
  --seed 42

echo ""
echo "Test completed! Check VRAM usage above."

 uv run train.py \
  --env_id tsp_20 \
  --cl_coeff 0.1 \
  --cl_temperature 0.1 \
  --cl_update_freq 5 \
  --num_envs 512 \
  --batch_size 512 \
  --num_sgd_batches_per_training_step 5

uv run train.py \
  --env_id tsp_20 \
  --cl_coeff 0.1 \
  --cl_temperature 0.1 \
  --cl_update_freq 5 \
  --num_envs 512 \
  --batch_size 512 \
  --num_sgd_batches_per_training_step 5 \
  --no-track