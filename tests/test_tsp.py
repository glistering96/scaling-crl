"""
Unit tests for TSP Environment

Tests cover:
- Environment initialization
- Reset functionality
- Step functionality
- Observation/action spaces
- Reward calculation
- Episode termination
- Goal-conditioned interface
- JAX/JIT compatibility
"""

import unittest
import sys
import os
sys.path.append(os.getcwd())

import jax
import jax.numpy as jp
from envs.tsp import TSP


class TestTSPEnvironment(unittest.TestCase):
    """Test suite for TSP environment."""
    
    def setUp(self):
        """Set up test fixtures."""
        self.rng = jax.random.PRNGKey(42)
        self.num_cities = 10
        self.env = TSP(num_cities=self.num_cities)
    
    def test_initialization(self):
        """Test TSP environment initialization."""
        # Test with different city counts
        for n_cities in [5, 10, 20, 50]:
            env = TSP(num_cities=n_cities)
            
            # Check action size
            self.assertEqual(env.action_size, 2)
            
            # Check observation size
            expected_obs_size = 2 + 2 * n_cities + n_cities + 2
            self.assertEqual(env.observation_size, expected_obs_size)
            
            # Check parameters
            self.assertEqual(env.num_cities, n_cities)
    
    def test_reset(self):
        """Test environment reset functionality."""
        state = self.env.reset(self.rng)
        
        # Check observation shape
        self.assertEqual(state.obs.shape, (self.env.observation_size,))
        
        # Check initial reward and done
        self.assertEqual(float(state.reward), 0.0)
        self.assertEqual(float(state.done), 0.0)
        
        # Check metrics exist
        self.assertIn("total_distance", state.metrics)
        self.assertIn("cities_visited", state.metrics)
        self.assertIn("success", state.metrics)
        
        # Check initial cities_visited is 1 (starting city)
        self.assertEqual(float(state.metrics["cities_visited"]), 1.0)
        
        # Check city coordinates are within bounds
        city_coords = state.info["city_coords"]
        self.assertEqual(city_coords.shape, (self.num_cities, 2))
        self.assertTrue(jp.all(city_coords >= -self.env.arena_size))
        self.assertTrue(jp.all(city_coords <= self.env.arena_size))
        
        # Check visited mask
        visited = state.info["visited"]
        self.assertEqual(visited.shape, (self.num_cities,))
        self.assertEqual(float(jp.sum(visited)), 1.0)  # Only first city visited
        self.assertEqual(float(visited[0]), 1.0)  # First city is visited
    
    def test_reset_reproducibility(self):
        """Test that same seed produces same initial state."""
        state1 = self.env.reset(jax.random.PRNGKey(123))
        state2 = self.env.reset(jax.random.PRNGKey(123))
        
        # Same seed should produce identical city coordinates
        self.assertTrue(jp.allclose(
            state1.info["city_coords"],
            state2.info["city_coords"]
        ))
        
        # Different seed should produce different coordinates
        state3 = self.env.reset(jax.random.PRNGKey(456))
        self.assertFalse(jp.allclose(
            state1.info["city_coords"],
            state3.info["city_coords"]
        ))
    
    def test_step_valid_action(self):
        """Test step with valid action."""
        state = self.env.reset(self.rng)
        
        # Take action toward second city
        city_coords = state.info["city_coords"]
        action = city_coords[1]  # Target second city
        
        next_state = self.env.step(state, action)
        
        # Check observation updated
        self.assertEqual(next_state.obs.shape, state.obs.shape)
        
        # Check cities_visited increased
        self.assertEqual(
            float(next_state.metrics["cities_visited"]),
            2.0
        )
        
        # Check reward is negative (distance penalty)
        self.assertLess(float(next_state.reward), 0.0)
        
        # Check not done yet (not all cities visited)
        self.assertEqual(float(next_state.done), 0.0)
        
        # Check visited mask updated
        self.assertEqual(float(next_state.info["visited"][1]), 1.0)
    
    def test_step_observation_correctness(self):
        """Test that observation contains correct information."""
        state = self.env.reset(self.rng)
        
        # Parse observation
        obs = state.obs
        current_pos = obs[:2]
        city_coords_flat = obs[2:2 + 2 * self.num_cities]
        visited = obs[2 + 2 * self.num_cities:2 + 3 * self.num_cities]
        goal = obs[-2:]
        
        # Check current pos matches first city
        expected_pos = state.info["city_coords"][0]
        self.assertTrue(jp.allclose(current_pos, expected_pos))
        
        # Check city coords match
        expected_coords = state.info["city_coords"].flatten()
        self.assertTrue(jp.allclose(city_coords_flat, expected_coords))
        
        # Check visited mask
        self.assertTrue(jp.allclose(visited, state.info["visited"]))
        
        # Check goal is starting city
        self.assertTrue(jp.allclose(goal, state.info["city_coords"][0]))
    
    def test_reward_calculation(self):
        """Test reward calculation matches distance."""
        state = self.env.reset(self.rng)
        
        city_coords = state.info["city_coords"]
        current_pos = state.info["current_pos"]
        
        # Target a specific city
        target_city_idx = 1
        action = city_coords[target_city_idx]
        
        # Calculate expected distance
        expected_distance = jp.linalg.norm(action - current_pos)
        expected_reward = -expected_distance * self.env.distance_penalty_scale
        
        next_state = self.env.step(state, action)
        
        # Check reward matches (within floating point tolerance)
        self.assertAlmostEqual(
            float(next_state.reward),
            float(expected_reward),
            places=5
        )
    
    def test_episode_termination(self):
        """Test episode terminates after visiting all cities and returning to start."""
        state = self.env.reset(self.rng)
        
        # Visit all cities sequentially
        for i in range(1, self.num_cities):
            city_coords = state.info["city_coords"]
            
            # Find next unvisited city
            visited = state.info["visited"]
            for j in range(self.num_cities):
                if visited[j] < 0.5:
                    action = city_coords[j]
                    break
            
            state = self.env.step(state, action)
        
        # After visiting all cities, episode should NOT be done yet
        self.assertEqual(float(state.done), 0.0)
        self.assertEqual(float(state.metrics["cities_visited"]), float(self.num_cities))

        # Perform one more step to return to start
        city_coords = state.info["city_coords"]
        action = city_coords[0] # Target start city

        state = self.env.step(state, action)

        # Now episode should be done
        self.assertEqual(float(state.done), 1.0)

        # Check if we returned to start
        current_pos = state.info["current_pos"]
        start_pos = city_coords[0]
        self.assertTrue(jp.allclose(current_pos, start_pos))
    
    def test_completion_bonus(self):
        """Test completion bonus is awarded when tour is completed (returned to start)."""
        state = self.env.reset(self.rng)
        
        # Visit all cities
        for i in range(1, self.num_cities):
            city_coords = state.info["city_coords"]
            visited = state.info["visited"]
            
            # Find next unvisited city
            for j in range(self.num_cities):
                if visited[j] < 0.5:
                    action = city_coords[j]
                    break
            
            state = self.env.step(state, action)

        # Check reward for last city visit (should NOT have bonus yet)
        self.assertLessEqual(float(state.reward), 0.0)
        
        # Perform return to start step
        city_coords = state.info["city_coords"]
        action = city_coords[0]
        
        prev_pos = state.info["current_pos"]
        dist_to_start = jp.linalg.norm(city_coords[0] - prev_pos)
        
        final_state = self.env.step(state, action)
        
        # Reward should include completion bonus
        expected_reward_without_bonus = -dist_to_start * self.env.distance_penalty_scale

        self.assertAlmostEqual(
            float(final_state.reward),
            float(expected_reward_without_bonus + self.env.completion_bonus),
            delta=0.1
        )
    
    def test_goal_conditioned_interface(self):
        """Test goal-conditioned interface."""
        state = self.env.reset(self.rng)
        
        # Goal should be starting city
        goal = state.obs[-2:]
        starting_city = state.info["city_coords"][0]
        
        self.assertTrue(jp.allclose(goal, starting_city))
        
        # Goal should remain constant throughout episode
        for i in range(3):
            city_coords = state.info["city_coords"]
            visited = state.info["visited"]
            
            # Find next unvisited city
            for j in range(self.num_cities):
                if visited[j] < 0.5:
                    action = city_coords[j]
                    break
            
            state = self.env.step(state, action)
            new_goal = state.obs[-2:]
            
            self.assertTrue(jp.allclose(new_goal, starting_city))
    
    def test_jit_compilation(self):
        """Test that reset and step can be JIT compiled."""
        # JIT compile reset
        jit_reset = jax.jit(self.env.reset)
        state = jit_reset(self.rng)
        
        self.assertEqual(state.obs.shape, (self.env.observation_size,))
        
        # JIT compile step
        jit_step = jax.jit(self.env.step)
        action = jp.array([0.0, 0.0])
        next_state = jit_step(state, action)
        
        self.assertEqual(next_state.obs.shape, (self.env.observation_size,))
    
    def test_vmap_compatibility(self):
        """Test environment works with vmap (batch processing)."""
        batch_size = 4
        
        # Create batch of random keys
        keys = jax.random.split(self.rng, batch_size)
        
        # Vmap reset
        vmap_reset = jax.vmap(self.env.reset)
        states = vmap_reset(keys)
        
        # Check batch dimensions
        self.assertEqual(states.obs.shape, (batch_size, self.env.observation_size))
        
        # Vmap step
        actions = jp.zeros((batch_size, 2))
        vmap_step = jax.vmap(self.env.step)
        next_states = vmap_step(states, actions)
        
        self.assertEqual(next_states.obs.shape, (batch_size, self.env.observation_size))
    
    def test_action_space_handling(self):
        """Test various action inputs."""
        state = self.env.reset(self.rng)
        
        # Test action within bounds
        action = jp.array([0.0, 0.0])
        next_state = self.env.step(state, action)
        self.assertIsNotNone(next_state)
        
        # Test action outside bounds
        action = jp.array([100.0, 100.0])
        next_state = self.env.step(state, action)
        self.assertIsNotNone(next_state)
        
        # Should select nearest unvisited city regardless
        self.assertGreater(float(next_state.metrics["cities_visited"]), 1.0)
    
    def test_no_revisit(self):
        """Test that visited cities cannot be revisited."""
        state = self.env.reset(self.rng)
        
        # Visit second city
        city_coords = state.info["city_coords"]
        action = city_coords[1]
        state = self.env.step(state, action)
        
        # Try to visit second city again (should go to different city)
        action = city_coords[1]
        prev_cities_visited = float(state.metrics["cities_visited"])
        state = self.env.step(state, action)
        
        # Should visit a different city
        new_cities_visited = float(state.metrics["cities_visited"])
        self.assertEqual(new_cities_visited, prev_cities_visited + 1)
        
        # Current city should NOT be city 1 (if there are other unvisited cities)
        if self.num_cities > 2:
            current_city_idx = int(state.info["current_city_idx"])
            self.assertNotEqual(current_city_idx, 1)


if __name__ == "__main__":
    unittest.main()
