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

## Feature Branch: tsp-discrete-action

**Status:** Implementation Complete & Verified Running
**Date:** 2026-01-20

### Problem

Previous attempts using continuous action space (x,y coordinates) and various goal representations (pos, greedy, tour_progress) failed to learn. The core issue was a mismatch between the inherently discrete nature of TSP (city selection) and the continuous control framework of scaling-crl.

### Solution: Discrete Action Space

Refactored the entire TSP pipeline to use discrete actions:

1. **Environment (`envs/tsp.py`):**
    - **Action Space:** Changed from Continuous(2) to Discrete(num_cities).
    - **Observation:** Simplified to `[current_city_idx (1), city_coords (2n), visited_mask (n), action_mask (n)]`. Removed complex goal signals.
    - **Step Logic:** Accepts `logits` or `index`. Uses `argmax` for deterministic city selection. Handles invalid actions via fallback to nearest unvisited city.
    - **Goal:** Implicitly defined by the task (visit all cities). Removed explicit goal vector for contrastive learning compatibility (using dummy goal).

2. **Actor (`train.py`):**
    - **DiscreteActor:** New class outputting `logits` (linear layer) instead of `means, log_stds`.
    - **Sampling:** Added categorical sampling (Gumbel-Softmax for training, Argmax for eval).

3. **Training Pipeline (`train.py`):**
    - **Actor Loss:** Updated to handle categorical distribution (log_prob of softmax).
    - **Critic Loss:** Updated to use dummy goal when `goal_start == goal_end`.
    - **Evaluation:** Updated `deterministic_actor_step` to handle discrete logits.

### Results

- Training pipeline runs successfully without crashing.

- Evaluation pipeline runs successfully.
- Next step: Monitor `categorical_accuracy` and `episode_return` to tune hyperparameters for discrete learning.

### Goal Signal Experiments (2026-01-21)

#### 1. 1D Goal Signal (`[improvement_ratio]`)

- **Attempt**: Simplified goal to just `improvement_ratio`, removed deterministic `normalized_progress`.
- **Result**: `logits_pos ≈ logits_neg` (approx -5.54). `categorical_accuracy ≈ 0.4%` (random).
- **Analysis**:
  - Goal values were diverse (1.8 ~ 2.4 across episodes).
  - However, `G_encoder` mapped these scalar values to indistinguishable 64D vectors.
  - InfoNCE loss failed to separate positive/negative pairs because all representations collapsed to a similar point.

#### 2. Fundamental Mismatch Identified

- **Ant Environment**: Goal is target (x,y) coordinate. State includes current (x,y). Critic learns "can I reach goal (x,y) from current (x,y)?". State and Goal share the same space.
- **TSP Environment**: Goal is `improvement_ratio` (scalar quality metric). State is `[visited_mask, current_city, coords]`. State and Goal are in completely disjoint spaces.
- **Conclusion**: Contrastive learning struggles because the relationship between "current partial tour" and "final improvement ratio" is too abstract and lack shared structure.

### Next Strategy: Hindsight Goal Relabeling

- Use the **actual final tour** (or next city) as the goal.
- This creates a structural link: "If I take this action, I will end up with *this* tour/city".
