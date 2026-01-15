#!/bin/bash
# TSP-20 Training Configuration
# Optimized for max 13GB VRAM usage

uv run train.py \
  --env_id tsp_20 \
  --eval_env_id tsp_20 \
  --num_epochs 50 \
  --total_env_steps 50000000 \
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
  --wandb_project_name "tsp-scaling-crl" \
  --seed 42
