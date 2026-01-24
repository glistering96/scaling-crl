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
        self._observation_size = (
            2 +  # current position (x, y)
            2 * num_cities +  # all city coordinates (flattened)
            num_cities +  # visited mask
            2  # starting city (goal for HER)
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
        
        # Initialize visited mask (first city is visited)
        visited = jp.zeros(self.num_cities, dtype=jp.float32)
        visited = visited.at[0].set(1.0)
        
        # Starting city serves as goal reference
        starting_city = city_coords[0]
        
        # Create observation including starting city
        obs = self._create_observation(current_pos, city_coords, visited, starting_city)
        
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
        
        # Check if all cities were already visited before this step
        all_visited_prev = jp.sum(visited) >= self.num_cities

        # Determine available cities
        # If all cities visited, we must return to start (index 0)
        # Otherwise, we can visit any unvisited city
        available_mask = jp.where(
            all_visited_prev,
            jp.arange(self.num_cities) == 0,  # Only start city available
            visited < 0.5                     # Only unvisited cities available
        )

        # Mask unavailable cities with large distance
        distances_to_action = jp.where(
            available_mask,
            distances_to_action,
            1e10
        )
        
        # Select nearest available city
        next_city_idx = jp.argmin(distances_to_action)
        next_pos = city_coords[next_city_idx]
        
        # Calculate distance traveled
        distance = jp.linalg.norm(next_pos - current_pos)
        
        # Update visited mask
        new_visited = visited.at[next_city_idx].set(1.0)
        
        # Check if all cities visited (after this step)
        # all_visited_now = jp.sum(new_visited) >= self.num_cities

        # Check if tour is complete (all visited AND returned to start)
        # We are done if we were already all visited and took a step (which must be to start)
        tour_complete = all_visited_prev
        
        # Calculate reward
        reward = -distance * self.distance_penalty_scale
        
        # Bonus for completing tour
        reward = jp.where(
            tour_complete,
            reward + self.completion_bonus,
            reward
        )
        
        # Episode done when tour complete
        done = jp.float32(tour_complete)
        
        # Update metrics
        total_distance = state.metrics["total_distance"] + distance
        cities_visited = jp.sum(new_visited)
        
        # Distance to goal (starting city) for metrics
        dist_to_goal = jp.linalg.norm(next_pos - city_coords[0])
        
        # Success: tour complete
        success = jp.float32(tour_complete)
        
        # Update seed for trajectory tracking
        if "steps" in state.info.keys():
            seed = state.info["seed"] + jp.where(state.info["steps"], 0, 1)
        else:
            seed = state.info["seed"]
        
        # Create new observation including starting city
        starting_city = city_coords[0]
        obs = self._create_observation(next_pos, city_coords, new_visited, starting_city)
        
        # Update info
        info = {
            "seed": seed,
            "city_coords": city_coords,
            "visited": new_visited,
            "current_pos": next_pos,
            "current_city_idx": next_city_idx,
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
    
    def _create_observation(
        self,
        current_pos: jax.Array,
        city_coords: jax.Array,
        visited: jax.Array,
        starting_city: jax.Array
    ) -> jax.Array:
        """
        Create observation vector.
        
        Args:
            current_pos: (2,) current position
            city_coords: (num_cities, 2) city coordinates
            visited: (num_cities,) visited mask
            starting_city: (2,) starting city position (goal)
            
        Returns:
            Flattened observation vector
        """
        obs = jp.concatenate([
            current_pos,  # Current position (2)
            city_coords.flatten(),  # All city coords (num_cities * 2)
            visited,  # Visited mask (num_cities)
            starting_city,  # Starting city (2) - goal for HER
        ])
        return obs

