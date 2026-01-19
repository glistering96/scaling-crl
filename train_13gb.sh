#!/bin/bash
# TSP-20 Training Configuration
# Optimized for 13GB GPU memory

uv run train.py \
  --env_id tsp_20 \
  --eval_env_id tsp_20 \
  --num_epochs 50 \
  --total_env_steps 50000000 \
  --num_envs 64 \
  --batch_size 64 \
  --critic_depth 4 \
  --actor_depth 4 \
  --actor_skip_connections 0 \
  --critic_skip_connections 0 \
  --critic_network_width 128 \
  --actor_network_width 128 \
  --episode_length 20 \
  --vis_length 100 \
  --max_replay_size 5000 \
  --min_replay_size 500 \
  --num_sgd_batches_per_training_step 400 \
  --track \
  --wandb_project_name "tsp-scaling-crl" \
  --wandb_mode "offline" \
  --seed 42
