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

###

TSP(외판원 순회 문제)는 미로 찾기랑은 성격이 조금 다릅니다. 미로 찾기는 "길이 뚫려 있나?"(Reachability)가 문제지만, TSP는 모든 도시가 연결되어 있어서 "어디로 가야 **이득(최단거리)**인가?"(Optimality)가 핵심이죠.

아까 설명해 드린 NeurIPS 논문의 아이디어(대조 학습)를 TSP에 적용하려면 관점을 **"연결 가능성"**에서 **"최적 연결성(Optimal Adjacency)"**으로 살짝 비틀어야 합니다.

가장 트렌디한 접근법(GNN + Contrastive Learning)을 3단계로 정리해 드릴게요.

1. 무엇을 "Positive(정답)"로 볼 것인가?
TSP에서 대조 학습의 목표는 **"이 도시(A) 다음에 저 도시(B)를 방문하는 게 정답(최적 경로)에 가까워!"**라는 걸 배우는 것입니다.

방법 A: 뷰(View) 변형 (Data Augmentation)
가장 많이 쓰이는 직관적인 방법입니다. TSP 문제(도시들의 좌표)를 그림이라고 생각하세요.

Original: 현재 도시들의 배치도.

Augmentation (변형): 이 배치도를 90도 회전시키거나, 좌우 반전시키거나, **전체 크기를 축소(Scaling)**합니다.

논리: 지도를 돌려본들 최적의 방문 순서(정답 경로)는 변하지 않아야겠죠?

Positive Pair: 원본 지도에서의 '도시 A'의 특징 벡터와, 회전된 지도에서의 '도시 A'의 특징 벡터. (이 둘은 같아야 함)

효과: 모델이 절대적인 좌표값(숫자)에 집착하지 않고, **도시들 간의 상대적인 구조(패턴)**를 파악하는 눈을 뜨게 됩니다.

방법 B: 좋은 경로 vs 나쁜 경로 (Trajectory Contrast)
아까 그 논문처럼 경로 자체를 비교하는 방법입니다.

Positive Pair: 현재 알고 있는 가장 좋은 경로(Best Route) 상에서 연결된 두 도시 (예: 서울 → 대전).

Negative Pair: 거리는 가깝지만 최적 경로에는 포함되지 않는 연결 (예: 서울 → 원주, 가깝지만 이번 경로에선 아님).

학습: "서울 다음엔 대전이 와야지, 원주가 오면 안 돼"라는 관계를 밀고 당기며 학습합니다.

1. 구체적인 구현 프로세스 (예시)
인코더 (눈): GNN(Graph Neural Network)이나 Transformer를 사용합니다. 도시들의 좌표를 입력받아 각 도시를 벡터(임베딩)로 변환합니다.

대조 학습 (뇌 단련):

지도를 돌리고 뒤집어서 인코더에 넣습니다.

Loss: 변형된 지도에서도 같은 도시는 같은 벡터 값을 내뱉도록 강제합니다. (Representation Learning)

디코더/정책 (행동):

잘 학습된 인코더의 벡터를 가지고, "자, 현재 서울에 있어. 다음 어디로 갈까?"를 결정합니다.

이때 대조 학습으로 단련된 모델은 단순히 거리만 재는 게 아니라, **"구조적으로 봤을 때 여기서는 이쪽으로 꺾는 게 이득이야"**라는 직관을 갖게 됩니다.

1. 실제 효과: "Heatmap(히트맵) 만들기"
이걸 실제로 적용하면 보통 **히트맵(Heatmap)**을 만드는 데 쓰입니다.

기존 방식: 모든 도시 쌍(N x N)에 대해 거리를 계산하고 고민함.

CL 적용 방식: 모델이 대조 학습을 통해 도시들 간의 **"궁합"**을 미리 계산합니다.

"도시 A와 도시 B는 물리적 거리는 10km지만, 최적 경로상에서 붙어있을 확률(Score)은 99%야." (Positive가 강함)

"도시 A와 도시 C는 거리는 5km로 더 가깝지만, 구조상 쟤네는 이어지면 안 돼. 확률 5%."

결과: 에이전트(Solver)는 확률이 높은(빨간색) 길만 따라서 쓱쓱 연결하면 순식간에 최적에 가까운 경로를 찾아냅니다.

요약
TSP에 적용하려면:

목표: "갈 수 있는 곳"이 아니라 **"같이 묶여야 하는 도시"**를 찾는다.

방법: 지도를 회전시키거나 반전시켜도 **"이 둘은 짝꿍이야"**라는 사실이 변하지 않음을 학습시킨다(Invariance).

결과: 모델이 좌표 숫자 놀음에서 벗어나 기하학적인 패턴을 이해하게 되어, 처음 보는 도시 배치도 더 잘 풀게 된다.

이 방식은 최근 Neural Combinatorial Optimization (NCO) 분야에서 아주 핫한 연구 주제입니다.

이 내용을 바탕으로 지금 코드 수정해줘봐

---

## TSPGoalEncoder 구현 성공 (2026-01-24)

### 문제 상황

이전에 시도한 Goal 신호들 (`improvement_ratio`, `normalized_progress`, `tour_distance`, `visit_order` 정수 인덱스)은 모두 실패:

- `logits_pos ≈ logits_neg` (~-5.5 동일)
- `categorical_accuracy ≈ 0.39%` (랜덤)
- InfoNCE Critic이 positive/negative pair를 구분하지 못함

### 근본 원인

**Goal에 Geometry 정보가 없었음:**

- `visit_order = [0, 3, 7, ...]` (도시 인덱스 순서)
- 같은 순서라도 도시 좌표가 다르면 완전히 다른 경로
- `G_encoder`가 순서만 받으면 geometry를 알 수 없음

**SA_encoder vs G_encoder 공간 불일치:**

- SA_encoder: `(node_embeddings, graph_embedding, action)` → 좌표 정보 포함
- G_encoder: `visit_order 정수` → 좌표 정보 없음

### 해결책: TSPGoalEncoder

**핵심 아이디어**: `visit_order` 순서대로 **Node Embeddings**를 gather해서 Goal 입력으로 사용

```python
class TSPGoalEncoder(nn.Module):
    """
    1. visit_order 인덱스로 node_embeddings 재정렬
    2. 방문 순서 positional encoding 추가
    3. Self-attention으로 sequence 처리
    4. Mask-weighted mean pooling
    5. MLP로 64차원 goal representation 출력
    """
```

### 결과 (성공!)

| Metric | 이전 (broken) | 이후 (fixed) | 변화 |
|--------|--------------|--------------|------|
| `logits_pos` | -5.545 | **-0.87** | ↑ (가까워짐) |
| `logits_neg` | -5.523 | **-22.06** | ↓ (멀어짐) |
| `categorical_accuracy` | 0.39% | **99.7%** | ↑↑↑ |
| `critic_loss` | 5.545 | **0.126** | ↓↓ |

**InfoNCE Critic이 정상 작동!**

### 남은 문제: Environment Reward 미사용

**현재 구조:**

```
Actor Loss = α * log_prob - Q
Q = -distance(SA_repr, G_repr)
```

- Environment reward (`-tour_distance`)는 **훈련에 사용되지 않음**
- 오직 evaluation metric으로만 기록됨
- Agent는 "visit_order에 도달하는 법"을 학습하지만
- **"어떤 visit_order가 좋은지"는 모름**

### 다음 단계: Goal에 Reward 포함?

**사용자 아이디어:**
> "Goal에 reward가 들어가야 하지 않나?"

**가능한 접근:**

1. Goal = `[visit_order_embedding, tour_distance]`
2. Goal sampling bias: 짧은 경로의 goal을 더 자주 샘플링
3. Reward-weighted InfoNCE: 좋은 경로의 positive pair에 더 높은 가중치

**TODO:**

- [x] Environment reward를 Goal에 포함하는 방법 실험
- [ ] episode_reward 개선 확인 (현재 ~-82, 목표 ~-60 greedy baseline)

---

## Experiment: Reward to Q-value (2026-01-24)

### 구현

1. **buffer.py**: HER에서 `future_cumsum_reward` 계산
   - 현재 state에서 sampled goal state까지의 cumulative reward
   - `extras["future_cumsum_reward"]`에 저장

2. **train.py**: Actor loss에서 Q-value에 reward 추가

   ```python
   future_reward = transitions.extras["future_cumsum_reward"]
   qf_pi = -dist(SA, G) + β * future_reward
   ```

   - `reward_weight_beta` 파라미터 추가 (default 1.0)

### 결과

| Metric | Reward 없음 | Reward 추가 (β=1.0) | 변화 |
|--------|------------|-------------------|------|
| `episode_reward` | -95~-105 (악화 중) | **-79~-82 (안정)** | ↑ |
| `categorical_accuracy` | 99.7% | 99.7% | 동일 |
| `critic_loss` | 0.13 | 0.14 | 동일 |

### 분석

- **긍정적**: episode_reward가 안정화됨 (악화 중지)
- **부정적**: greedy baseline (-60)보다 여전히 높음

### 남은 문제

1. **Exploration 부족**: Agent가 현재 policy로 수집한 경로만 학습
   - Random policy의 경로는 대부분 나쁨 → 좋은 goal 학습 기회 제한

2. **β 튜닝 필요**: β=1.0이 최적이 아닐 수 있음
   - 너무 작으면: goal-reaching만 학습
   - 너무 크면: goal-reaching 무시

3. **Inference 문제**:
   - Training: "좋은 goal에 도달" 학습
   - Inference: 어떤 goal을 목표로 해야 하는지?

### 다음 실험 아이디어

1. **β 튜닝**: 0.1, 0.5, 2.0, 5.0 등 테스트
2. **Goal 조건화 inference**: 평가 시 optimal goal 지정
3. **Self-imitation learning**: 좋은 경로만 buffer에 저장
4. **TD learning 추가**: InfoNCE + TD-based critic
