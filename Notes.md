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

#### [SETUP] Created feature branch

- Branch: `feature/tsp-environment`
- Created from: `main`
- Purpose: Isolate TSP implementation from main codebase

---

## Implementation Progress

### Phase 1: Research & Planning ✓

- [x] Analyzed existing environment structure (Ant, Reacher, Humanoid)
- [x] Designed TSP environment compatible with Brax/JAX
- [x] Created implementation plan with unit tests
- [x] Established git branching strategy

### Phase 2: Git Setup ⏳

- [x] Created feature branch: `feature/tsp-environment`
- [ ] Initial commit with environment implementation

### Phase 3: Environment Implementation 🔄

- Status: In progress
- Next: Implement TSP environment class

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
