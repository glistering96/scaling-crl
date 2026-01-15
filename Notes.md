# TSP Environment Integration Notes

## Date: 2026-01-15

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

#### [TSP] Add TSP environment implementation and unit tests

- **Commit**: 6c4ab5d
- **Date**: 2026-01-15
- **Changes**:
  - Implemented `envs/tsp.py` with goal-conditioned interface
  - Created comprehensive test suite (13 tests, all passing)
  - Added `Notes.md` for tracking implementation
  - Tests verify: init, reset, step, rewards, termination, JAX compatibility

#### [INTEGRATION] Register TSP environment in training pipeline

- **Commit**: Pending
- **Date**: 2026-01-15
- **Changes**:
  - Modified `train.py` to register TSP environment
  - Supports configurable city counts (`tsp_10`, `tsp_20`, etc.)
  - Verified basic initialization works correctly

---

## Implementation Progress

### Phase 1: Research & Planning ✓

- [x] Analyzed existing environment structure (Ant, Reacher, Humanoid)
- [x] Designed TSP environment compatible with Brax/JAX
- [x] Created implementation plan with unit tests
- [x] Established git branching strategy

### Phase 2: Git Setup ✓

- [x] Created feature branch: `feature/tsp-environment`
- [x] Initial commit with environment implementation (6c4ab5d)

### Phase 3: Environment Implementation ✓

- [x] Status: **Completed**
- [x] Implemented TSP environment class (`envs/tsp.py`)
- [x] All functionality working: reset, step, rewards, termination
- [x] JAX/JIT compatible, vmap-able
- [x] Goal-conditioned interface implemented
- [x] Integrated with `train.py` (supports `tsp_10`, `tsp_20`, etc.)

### Phase 4: Unit Tests ✓

- [x] Status: **Completed**
- [x] Created comprehensive test suite (`tests/test_tsp.py`)
- [x] All 13 tests passing
- [x] Coverage: initialization, reset, step, rewards, termination, goal-conditioning, JAX compatibility

### Phase 5: Configuration & Optimization 🔄

- Status: In progress
- Next: Run initial training to measure VRAM usage

---

## Technical Decisions

### TSP Environment Design

**Formulation**: Goal-conditioned RL

- **State Space**:
  - Current city position (index)
  - City coordinates (2D: x, y)
  - Visited mask (binary array)
  - Current robot position (x, y)
  
- **Action Space**: Continuous (x, y) coordinates
  - Agent outputs target coordinates
  - Environment selects nearest unvisited city
  
- **Goal**: Return to starting city after visiting all cities

- **Reward Structure**: Dense rewards
  - Per-step: Negative distance traveled
  - Completion bonus: When all cities visited and returned to start

- **Episode Length**: Equals number of cities

### Memory Optimization (13GB VRAM)

- Number of parallel environments: 256 (reduced from typical 512)
- Actor depth: 8 layers
- Critic depth: 8 layers
- Batch size: 256
- Network width: 256

---

## Next Steps

1. Implement TSP environment class
2. Create comprehensive unit tests
3. Integrate with training pipeline
4. Run initial experiments
5. Monitor and optimize VRAM usage

---

## Issues & Resolutions

_To be filled as issues arise_

---

## References

- Paper: arXiv:2503.14858
- Codebase: <https://github.com/wang-kevin3290/scaling-crl>
