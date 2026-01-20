# TSP Environment Integration Notes

## Date: 2026-01-15 (Updated: 2026-01-19)

### Overview

Integrating a Traveling Salesman Problem (TSP) environment into the scaling-crl codebase based on the paper "1000 Layer Networks for Self-Supervised RL" (arXiv:2503.14858).

### Implementation Plan Summary

- **Goal**: Add TSP as a goal-conditioned RL environment
- **VRAM Target**: Max 13GB
- **Testing**: Comprehensive unit tests for all components
- **Version Control**: Git feature branches with structured commits

---

## Git Workflow

### Branch Structure

- `main`: Stable baseline
- `feature/tsp-environment`: Development branch for TSP integration

### Commit Log

| Commit | Date | Description |
|--------|------|-------------|
| 6c4ab5d | 2026-01-15 | TSP environment implementation and unit tests |
| c76b5d2 | 2026-01-15 | Training pipeline integration |
| 7b10878 | 2026-01-15 | Training configuration scripts |
| 69ddc60 | 2026-01-15 | Goal-conditioned RL configuration fix |
| cecb8f2 | 2026-01-19 | TensorBoard logging and training config |

---

## Implementation Progress

| Phase | Status |
|-------|--------|
| 1. Research & Planning | ✅ Complete |
| 2. Git Setup | ✅ Complete |
| 3. Environment Implementation | ✅ Complete |
| 4. Unit Tests | ✅ Complete (13/13 passing) |
| 5. Configuration & Optimization | ✅ Complete |
| 6. Training & Verification | ✅ Complete |
| 7. Documentation | 🔄 In Progress |

---

## Training Results (TSP-20)

**Configuration**:

- Epochs: 41/50 (stopped early)
- Batch size: 128
- Network depth: 8 layers
- Skip connections: 2

**Performance**:

- Episode reward: -176 → -160 (9% improvement)
- Training speed: 150-270K steps/second
- Total env steps: ~42M

**Monitoring**:

- TensorBoard logging enabled
- View at: <http://localhost:6006>

---

## Technical Decisions

### TSP Environment Design

- **State**: current_pos + city_coords + visited_mask + starting_city
- **Action**: Continuous (x, y) coordinates → nearest unvisited city
- **Goal**: Starting city (for HER framework)
- **Reward**: Dense negative distance + completion bonus

### Memory Configuration (13GB VRAM)

- num_envs: 128
- batch_size: 128
- actor/critic_depth: 8
- network_width: 256
- max_replay_size: 5000

---

## Issues & Resolutions

1. **Brax package bugs**: Fixed contact.py and json.py per README
2. **Goal dimension mismatch**: Fixed by including starting_city in observation
3. **TensorBoard logging**: Created custom logger (simple_tb_logger.py)

---

## References

- Paper: arXiv:2503.14858
- Codebase: <https://github.com/wang-kevin3290/scaling-crl>

---

## Goal-Conditioned RL Experiments (2026-01-20)

### Problem Statement

Contrastive RL uses goal-conditioned learning where the critic predicts "reachability" between states. We tried multiple goal representations for TSP.

### Experiments Tried

| Goal | Result | Issue |
|------|--------|-------|
| `current_pos` (like Ant) | -1.91 (worse) | Position doesn't capture tour progress |
| `tour_progress` [visited_ratio, efficiency] | +1.20 (slight) | Monotonic → trivially predictable |
| `displacement` (movement vector) | Failed | cat_accuracy=0, entropy collapsed |
| `greedy_improvement` [1-dist/greedy, progress] | Failed | Same metrics collapse |

### Root Cause Analysis

**Fundamental Framework Mismatch:**

| JaxGCRL (Navigation) | TSP |
|---------------------|-----|
| Goal = target **position** | Goal = visit **sequence** |
| Action = (x,y) **coordinates** | Action = **which city** |
| Continuous state space | Discrete optimization |

The contrastive RL framework is designed for **continuous goal-reaching** (like robot navigation), not **combinatorial optimization** (like TSP).

### Key Observations

1. `categorical_accuracy: 0` - Critic can't distinguish positive/negative pairs
2. `logits_pos: 0` - No learning signal generated
3. `sample_entropy: negative` - Policy collapsed to deterministic
4. `actor/critic_loss: 4.85` - Converged to same value (training collapse)

### Conclusion

To make TSP work with contrastive RL, need fundamental changes:

1. **Discrete action space** - Select city index, not (x,y) coordinates
2. **Sequence-aware goal** - Goal should capture permutation quality
3. **Or use different algorithm** - PPO/SAC with tour length reward

---

## Next Steps (TODO)

- [ ] Convert action space from continuous (x,y) to discrete (city index)
- [ ] Redesign observation for sequence prediction
- [ ] Test with discrete action contrastive RL (if supported)
- [ ] Consider alternative: standard RL with dense reward
