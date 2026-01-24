"""
Traveling Salesman Problem (TSP) Environment for Goal-Conditioned RL

This environment implements TSP as a goal-conditioned reinforcement learning task.
The agent must visit all cities and return to the starting position.
"""

from typing import Tuple
from brax.envs.base import State
import jax
from jax import numpy as jp


class TSP:
    """
    Traveling Salesman Problem environment.
    
    The agent navigates in a 2D space visiting cities. The goal is to visit all cities
    exactly once and return to the starting position with minimal total distance.
    
    State:
        - current_pos: (x, y) coordinates of current position
        - city_coords: (n_cities, 2) coordinates of all cities
        - visited: (n_cities,) binary mask of visited cities
        - goal: (2,) starting city coordinates (goal-conditioned)
    
    Action:
        - Continuous (x, y) target coordinates
        - Nearest unvisited city to target is selected
    
    Reward:
        - Dense: Negative Euclidean distance traveled per step
        - Completion bonus when all cities visited
    """
    
    def __init__(
        self,
        num_cities: int = 20,
        arena_size: float = 10.0,
        completion_bonus: float = 10.0,
        distance_penalty_scale: float = 1.0,
        backend: str = "positional",
        **kwargs
    ):
        """
        Initialize TSP environment.
        
        Args:
            num_cities: Number of cities in the TSP instance
            arena_size: Size of the 2D arena (cities in [-arena_size, arena_size])
            completion_bonus: Bonus reward for completing the tour
            distance_penalty_scale: Scale factor for distance penalty
            backend: Computation backend (unused, for compatibility)
        """
        self.num_cities = num_cities
        self.arena_size = arena_size
        self.completion_bonus = completion_bonus
        self.distance_penalty_scale = distance_penalty_scale
        self.backend = backend
        
        # For discrete action space: select city index directly
        self._action_size = num_cities  # Discrete: select which city to visit
        # Observation: city_coords + action_mask + visited_mask + current_city_idx + visit_order + total_distance
        # Goal = [visit_order (n), normalized_total_distance (1)] for reward-conditioned GCRL
        self._observation_size = (
            2 * num_cities +  # all city coordinates (flattened)
            num_cities +  # action mask (1 = invalid/visited)
            num_cities +  # visited mask (1 = visited)
            1 +  # current city index
            num_cities +  # visit_order: sequence of visited city indices
            1  # normalized_total_distance (reward signal for goal conditioning)
        )
        
    @property
    def observation_size(self) -> int:
        """Return observation space dimension."""
        return self._observation_size
    
    @property
    def action_size(self) -> int:
        """Return action space dimension."""
        return self._action_size
    
    def reset(self, rng: jax.Array) -> State:
        """
        Reset the environment to initial state.
        
        Args:
            rng: JAX random key
            
        Returns:
            Initial state with randomly placed cities
        """
        rng, rng_cities = jax.random.split(rng)
        
        # Generate random city coordinates
        city_coords = jax.random.uniform(
            rng_cities,
            shape=(self.num_cities, 2),
            minval=-self.arena_size,
            maxval=self.arena_size
        )
        
        # Start at first city (index 0)
        current_city_idx = 0
        current_pos = city_coords[0]
        
        # Compute greedy baseline tour distance
        greedy_distance = self._compute_greedy_distance(city_coords)
        
        # Initialize visited mask (first city is visited)
        visited = jp.zeros(self.num_cities, dtype=jp.float32)
        visited = visited.at[0].set(1.0)
        
        # Action mask: 1 = invalid (can't visit), 0 = valid
        action_mask = visited.copy()  # Can't revisit already visited cities
        
        # Visit order for GCRL goal: track sequence of visited cities
        # Initialize with -1 (unvisited), then set first city
        visit_order = jp.full(self.num_cities, -1, dtype=jp.float32)
        visit_order = visit_order.at[0].set(jp.float32(current_city_idx))  # First visit
        num_visited = jp.int32(1)
        
        # Total distance for reward-conditioned goal
        total_distance = jp.float32(0.0)
        
        obs = self._create_observation(
            current_city_idx, city_coords, visited, action_mask, visit_order, total_distance, greedy_distance
        )
        
        # Create a minimal pipeline state for Brax compatibility
        from collections import namedtuple
        PipelineState = namedtuple('PipelineState', ['step'])
        reward, done, zero = jp.zeros(3)
        
        metrics = {
            "total_distance": zero,
            "cities_visited": jp.float32(1),  # Start city counts as visited
            "success": zero,
            "current_city_idx": jp.float32(current_city_idx),
            "dist_to_goal": zero,
        }
        
        info = {
            "seed": 0,
            "city_coords": city_coords,
            "visited": visited,
            "current_pos": current_pos,
            "current_city_idx": current_city_idx,
            "total_distance": jp.float32(0.0),
            "greedy_distance": greedy_distance,
            "visit_order": visit_order,  # Track visit sequence for Goal
            "num_visited": num_visited,  # Track how many cities visited
        }
        
        pipeline_state = None
        
        state = State(pipeline_state, obs, reward, done, metrics)
        state.info.update(info)
        
        return state
    
    def step(self, state: State, action: jax.Array) -> State:
        """
        Execute one step in the environment.
        
        Args:
            state: Current state
            action: Scalar city index OR one-hot encoded action (num_cities,)
            
        Returns:
            Next state after visiting the selected city
        """
        # Extract TSP-specific state from info
        city_coords = state.info["city_coords"]
        visited = state.info["visited"]
        current_pos = state.info["current_pos"]
        current_city_idx = state.info["current_city_idx"]
        total_distance = state.info["total_distance"]
        greedy_distance = state.info["greedy_distance"]
        visit_order = state.info["visit_order"]
        num_visited = state.info["num_visited"]
        
        # Action is logits/softmax from actor (num_cities,)
        # Take argmax to get selected city index
        next_city_idx = jp.argmax(action)
        
        # Mask invalid actions: if selected city is already visited, pick nearest unvisited
        is_valid = visited[next_city_idx] < 0.5
        
        # Fallback: find nearest unvisited city if action is invalid
        distances_from_current = jp.linalg.norm(city_coords - current_pos[None, :], axis=1)
        masked_distances = jp.where(visited > 0.5, jp.float32(1e10), distances_from_current)
        fallback_city_idx = jp.argmin(masked_distances)
        
        # Use selected city if valid, otherwise fallback
        next_city_idx = jp.where(is_valid, next_city_idx, fallback_city_idx)
        next_pos = city_coords[next_city_idx]
        
        # Calculate distance traveled
        distance = jp.linalg.norm(next_pos - current_pos)
        
        # Update visited mask and total distance
        new_visited = visited.at[next_city_idx].set(1.0)
        new_total_distance = total_distance + distance
        
        # Check if all cities visited
        all_visited = jp.sum(new_visited) >= self.num_cities
        
        # Calculate reward: negative distance + completion bonus
        reward = -distance * self.distance_penalty_scale
        reward = jp.where(all_visited, reward + self.completion_bonus, reward)
        
        # Episode done when all cities visited
        done = jp.float32(all_visited)
        
        # Create action mask for next step (visited = invalid)
        action_mask = new_visited.copy()
        
        # Update visit order: add newly visited city at next position
        new_visit_order = visit_order.at[num_visited].set(jp.float32(next_city_idx))
        new_num_visited = num_visited + 1
        
        # Create new observation
        obs = self._create_observation(
            next_city_idx, city_coords, new_visited, action_mask, new_visit_order, new_total_distance, greedy_distance
        )
        
        # Update metrics
        cities_visited = jp.sum(new_visited)
        dist_to_goal = jp.linalg.norm(next_pos - city_coords[0])
        success = jp.float32(all_visited & (dist_to_goal < 0.5))
        
        # Update seed for trajectory tracking
        seed = state.info.get("seed", 0)
        if "steps" in state.info:
            seed = seed + jp.where(state.info["steps"], 0, 1)
        
        info = {
            "seed": seed,
            "city_coords": city_coords,
            "visited": new_visited,
            "current_pos": next_pos,
            "current_city_idx": next_city_idx,
            "total_distance": new_total_distance,
            "greedy_distance": greedy_distance,
            "visit_order": new_visit_order,
            "num_visited": new_num_visited,
        }
        
        metrics = {
            "total_distance": new_total_distance,
            "cities_visited": cities_visited,
            "success": success,
            "current_city_idx": jp.float32(next_city_idx),
            "dist_to_goal": dist_to_goal,
        }
        
        new_state = state.replace(obs=obs, reward=reward, done=done)
        new_state.metrics.update(metrics)
        new_state.info.update(info)
        
        return new_state
    
    def _compute_greedy_distance(self, city_coords: jax.Array) -> jax.Array:
        """
        Compute greedy nearest-neighbor tour distance as baseline.
        
        Args:
            city_coords: (num_cities, 2) city coordinates
            
        Returns:
            Total distance of greedy tour
        """
        def greedy_step(carry, _):
            current_idx, visited, total_dist = carry
            current_pos = city_coords[current_idx]
            
            # Find closest unvisited city
            distances = jp.linalg.norm(city_coords - current_pos[None, :], axis=1)
            masked_distances = jp.where(visited > 0.5, jp.float32(1e10), distances)
            next_idx = jp.argmin(masked_distances)
            step_dist = masked_distances[next_idx]
            
            # Update visited and distance
            new_visited = visited.at[next_idx].set(1.0)
            new_total = total_dist + jp.where(step_dist < 1e9, step_dist, 0.0)
            
            return (next_idx, new_visited, new_total), None
        
        # Start from city 0
        init_visited = jp.zeros(self.num_cities).at[0].set(1.0)
        init_carry = (jp.int32(0), init_visited, jp.float32(0.0))
        
        # Run greedy for n-1 steps
        (final_idx, _, greedy_dist), _ = jax.lax.scan(
            greedy_step, init_carry, None, length=self.num_cities - 1
        )
        
        # Add return to start
        return_dist = jp.linalg.norm(city_coords[final_idx] - city_coords[0])
        total_greedy = greedy_dist + return_dist
        
        return total_greedy
    
    def _get_closest_unvisited(
        self,
        current_pos: jax.Array,
        city_coords: jax.Array,
        visited: jax.Array
    ) -> jax.Array:
        """
        Get the position of the closest unvisited city.
        
        Args:
            current_pos: (2,) current position
            city_coords: (num_cities, 2) city coordinates
            visited: (num_cities,) visited mask (1.0 = visited)
            
        Returns:
            (2,) position of closest unvisited city (or current_pos if all visited)
        """
        # Compute distances to all cities
        distances = jp.linalg.norm(city_coords - current_pos[None, :], axis=1)
        
        # Mask visited cities with large distance
        masked_distances = jp.where(visited > 0.5, jp.float32(1e10), distances)
        
        # Find closest unvisited city
        closest_idx = jp.argmin(masked_distances)
        closest_pos = city_coords[closest_idx]
        
        # If all cities visited, return current_pos
        all_visited = jp.sum(visited) >= self.num_cities
        closest_pos = jp.where(all_visited, current_pos, closest_pos)
        
        return closest_pos
    
    def _create_observation(
        self,
        current_city_idx: jax.Array,
        city_coords: jax.Array,
        visited: jax.Array,
        action_mask: jax.Array,
        visit_order: jax.Array,
        total_distance: jax.Array,
        greedy_distance: jax.Array
    ) -> jax.Array:
        """
        Create observation vector for discrete action space.
        
        Args:
            current_city_idx: Scalar, current city index
            city_coords: (num_cities, 2) city coordinates
            visited: (num_cities,) visited mask (1 = visited)
            action_mask: (num_cities,) action mask (1 = invalid)
            visit_order: (num_cities,) sequence of visited city indices (-1 = unvisited)
            total_distance: Scalar, cumulative tour distance
            greedy_distance: Scalar, greedy baseline for normalization
            
        Returns:
            Flattened observation vector (2n + n + n + 1 + n + 1 dims)
        """
        # Normalize visit_order: -1 -> 0, city indices -> (idx + 1) / num_cities
        # This keeps values in [0, 1] range for neural network
        normalized_visit_order = (visit_order + 1) / self.num_cities
        
        # Normalize total_distance by greedy_distance to get ~[0, 2] range
        # Lower is better: 0.5 means half of greedy, 1.0 means equal to greedy, 2.0 means twice greedy
        normalized_distance = total_distance / (greedy_distance + 1e-6)
        
        obs = jp.concatenate([
            city_coords.reshape(-1),  # All city coords (n * 2)
            action_mask.reshape(-1),  # Action mask (n)
            visited.reshape(-1),  # Visited mask (n)
            jp.array([jp.float32(current_city_idx)]).reshape(-1),  # Current city (1)
            normalized_visit_order.reshape(-1),  # Visit order sequence (n)
            jp.array([normalized_distance]).reshape(-1),  # Normalized distance (1) - REWARD SIGNAL
        ])
        return obs

