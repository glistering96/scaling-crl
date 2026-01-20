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
        
        # For compatibility with Brax wrapper, we define action/obs sizes  
        self._action_size = 2  # (x, y) target coordinates
        # Observation: tour_progress + current_pos + city_coords + visited + starting_city
        # Goal = tour_progress from future states (indices 0:2)
        # tour_progress = [visited_count/n_cities, efficiency]
        self._observation_size = (
            2 +  # tour_progress [GOAL extracted from here]
            2 +  # current position (x, y)
            2 * num_cities +  # all city coordinates (flattened)
            num_cities +  # visited mask
            2  # starting city 
        )
        # Maximum possible distance for efficiency calculation
        self._max_possible_dist = arena_size * jp.sqrt(2) * num_cities
        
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
        
        # Initialize visited mask (first city is visited)
        visited = jp.zeros(self.num_cities, dtype=jp.float32)
        visited = visited.at[0].set(1.0)
        
        # Starting city serves as goal reference
        starting_city = city_coords[0]
        
        # Compute greedy baseline for this instance
        greedy_distance = self._compute_greedy_distance(city_coords)
        
        # Initial goal signal: [improvement_ratio, normalized_progress]
        # At start: no improvement (0) and no progress (0)
        improvement_ratio = jp.float32(0.0)  # Will improve as agent beats greedy
        normalized_progress = jp.float32(0.0)  # 0% of tour complete
        goal_signal = jp.array([improvement_ratio, normalized_progress])
        
        # Create observation with goal_signal at start
        obs = self._create_observation(goal_signal, current_pos, city_coords, visited, starting_city)
        
        # Create a minimal pipeline state for Brax compatibility
        # Using a simple dict-like structure
        from collections import namedtuple
        PipelineState = namedtuple('PipelineState', ['step'])
        pipeline_state = PipelineState(step=jp.float32(0))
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
            "city_coords": city_coords,  # Store for step function
            "visited": visited,
            "current_pos": current_pos,
            "current_city_idx": current_city_idx,
            "greedy_distance": greedy_distance,  # Store baseline for comparison
        }
        
        # Create a dummy pipeline_state (TSP doesn't use Brax physics)
        # We'll use a minimal placeholder
        pipeline_state = None
        
        state = State(pipeline_state, obs, reward, done, metrics)
        state.info.update(info)
        
        return state
    
    def step(self, state: State, action: jax.Array) -> State:
        """
        Execute one step in the environment.
        
        Args:
            state: Current state
            action: (2,) array with target (x, y) coordinates
            
        Returns:
            Next state after moving to nearest unvisited city
        """
        # Extract TSP-specific state from info
        city_coords = state.info["city_coords"]
        visited = state.info["visited"]
        current_pos = state.info["current_pos"]
        current_city_idx = state.info["current_city_idx"]
        
        # Find nearest unvisited city to action target
        distances_to_action = jp.linalg.norm(
            city_coords - action[None, :], axis=1
        )
        
        # Mask visited cities with large distance
        distances_to_action = jp.where(
            visited > 0.5,
            jp.full_like(distances_to_action, 1e10),
            distances_to_action
        )
        
        # Select nearest unvisited city
        next_city_idx = jp.argmin(distances_to_action)
        next_pos = city_coords[next_city_idx]
        
        # Calculate distance traveled
        distance = jp.linalg.norm(next_pos - current_pos)
        
        # Update visited mask
        new_visited = visited.at[next_city_idx].set(1.0)
        
        # Check if all cities visited
        all_visited = jp.sum(new_visited) >= self.num_cities
        
        # Calculate reward
        reward = -distance * self.distance_penalty_scale
        
        # Bonus for completing tour (all cities visited)
        reward = jp.where(
            all_visited,
            reward + self.completion_bonus,
            reward
        )
        
        # Episode done when all cities visited
        done = jp.float32(all_visited)
        
        # Update metrics
        total_distance = state.metrics["total_distance"] + distance
        cities_visited = jp.sum(new_visited)
        
        # Distance to goal (starting city) for metrics
        dist_to_goal = jp.linalg.norm(next_pos - city_coords[0])
        
        # Success: all cities visited and back near start
        success = jp.float32(all_visited & (dist_to_goal < 0.5))
        
        # Update seed for trajectory tracking
        if "steps" in state.info.keys():
            seed = state.info["seed"] + jp.where(state.info["steps"], 0, 1)
        else:
            seed = state.info["seed"]
        
        # Compute goal signal based on improvement over greedy baseline
        greedy_distance = state.info["greedy_distance"]
        # improvement_ratio: how much better than greedy (can be negative if worse)
        # At tour end, best possible is 1.0 (perfect tour), worst is negative
        improvement_ratio = jp.clip(1.0 - total_distance / greedy_distance, -1.0, 1.0)
        # normalized_progress: how far along in the tour
        normalized_progress = cities_visited / self.num_cities
        goal_signal = jp.array([improvement_ratio, normalized_progress])
        
        # Create new observation with goal_signal at start
        starting_city = city_coords[0]
        obs = self._create_observation(goal_signal, next_pos, city_coords, new_visited, starting_city)
        
        # Update info (preserve greedy_distance)
        info = {
            "seed": seed,
            "city_coords": city_coords,
            "visited": new_visited,
            "current_pos": next_pos,
            "current_city_idx": next_city_idx,
            "greedy_distance": greedy_distance,  # Preserve baseline
        }
        
        # Update metrics
        metrics = {
            "total_distance": total_distance,
            "cities_visited": cities_visited,
            "success": success,
            "current_city_idx": jp.float32(next_city_idx),
            "dist_to_goal": dist_to_goal,
        }
        
        # Create new state
        new_state = state.replace(
            obs=obs,
            reward=reward,
            done=done,
        )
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
        tour_progress: jax.Array,
        current_pos: jax.Array,
        city_coords: jax.Array,
        visited: jax.Array,
        starting_city: jax.Array
    ) -> jax.Array:
        """
        Create observation vector with tour_progress as goal at start.
        
        Args:
            tour_progress: (2,) [visited_ratio, efficiency] - GOAL for contrastive RL
            current_pos: (2,) current position
            city_coords: (num_cities, 2) city coordinates
            visited: (num_cities,) visited mask
            starting_city: (2,) starting city position
            
        Returns:
            Flattened observation vector (66 dims for n=20)
        """
        obs = jp.concatenate([
            tour_progress,  # Tour progress (2) - GOAL indices 0:2
            current_pos,  # Current position (2)
            city_coords.flatten(),  # All city coords (num_cities * 2)
            visited,  # Visited mask (num_cities)
            starting_city,  # Starting city (2)
        ])
        return obs

