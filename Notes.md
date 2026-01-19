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
