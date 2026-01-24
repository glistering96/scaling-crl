import jax
import flax
import functools
import jax.numpy as jnp

from jax import flatten_util
from brax.training.types import PRNGKey

@flax.struct.dataclass
class ReplayBufferState:
  """Contains data related to a replay buffer."""

  data: jnp.ndarray
  rewards: jnp.ndarray  # Store future_cumsum_reward for prioritized sampling
  insert_position: jnp.ndarray
  sample_position: jnp.ndarray
  key: PRNGKey

class TrajectoryUniformSamplingQueue():
    """
    Base class for limited-size FIFO reply buffers.

    Implements an `insert()` method which behaves like a limited-size queue.
    I.e. it adds samples to the end of the queue and, if necessary, removes the
    oldest samples form the queue in order to keep the maximum size within the
    specified limit.

    Derived classes must implement the `sample()` method.
    """
    def __init__(
        self,
        max_replay_size: int,
        dummy_data_sample,
        sample_batch_size: int,
        num_envs: int,
        episode_length: int,
    ):

        self._flatten_fn = jax.vmap(jax.vmap(lambda x: flatten_util.ravel_pytree(x)[0]))
        dummy_flatten, self._unflatten_fn = flatten_util.ravel_pytree(dummy_data_sample)
        self._unflatten_fn = jax.vmap(jax.vmap(self._unflatten_fn))
        data_size = len(dummy_flatten)
        print(f"data_size: {data_size}", flush=True)

        self._data_shape = (max_replay_size, num_envs, data_size)
        self._data_dtype = dummy_flatten.dtype
        self._sample_batch_size = sample_batch_size
        self._size = 0
        self.num_envs = num_envs
        self.episode_length = episode_length

    def init(self, key):
        return ReplayBufferState(
            data=jnp.zeros(self._data_shape, self._data_dtype),
            rewards=jnp.full((self._data_shape[0], self.num_envs), -1e9, dtype=jnp.float32),  # (max_size, num_envs)
            sample_position=jnp.zeros((), jnp.int32),
            insert_position=jnp.zeros((), jnp.int32),
            key=key,
        )

    def insert(self, buffer_state, samples):
        """Insert data into the replay buffer."""
        self.check_can_insert(buffer_state, samples, 1)
        return self.insert_internal(buffer_state, samples)
    
    def check_can_insert(self, buffer_state, samples, shards):
        """Checks whether insert operation can be performed."""
        assert isinstance(shards, int), "This method should not be JITed."
        insert_size = jax.tree_util.tree_flatten(samples)[0][0].shape[0] // shards
        if self._data_shape[0] < insert_size:
            raise ValueError(
                "Trying to insert a batch of samples larger than the maximum replay"
                f" size. num_samples: {insert_size}, max replay size"
                f" {self._data_shape[0]}"
            )
        self._size = min(self._data_shape[0], self._size + insert_size)

    def check_can_sample(self, buffer_state, shards):
        """Checks whether sampling can be performed. Do not JIT this method."""
        pass

    def insert_internal(
        self, buffer_state, samples
    ):
        """Insert data in the replay buffer.

        Args:
          buffer_state: Buffer state
          samples: Sample to insert with a leading batch size.

        Returns:
          New buffer state.
        """
        if buffer_state.data.shape != self._data_shape:
            raise ValueError(
                f"buffer_state.data.shape ({buffer_state.data.shape}) "
                f"doesn't match the expected value ({self._data_shape})"
            )

        update_rewards = samples.extras["future_cumsum_reward"] # (unroll_len, num_envs)

        # Remove future_cumsum_reward from extras before flattening, 
        # as it is not part of the initialized data shape
        extras = samples.extras.copy()
        if "future_cumsum_reward" in extras:
            del extras["future_cumsum_reward"]
        
        # samples is a NamedTuple (Transition), so we use _replace
        clean_samples = samples._replace(extras=extras)
        
        update = self._flatten_fn(clean_samples) #Updates has shape (unroll_len, num_envs, self._data_shape[-1])
        
        data = buffer_state.data #shape = (max_replay_size, num_envs, data_size)
        rewards = buffer_state.rewards #shape = (max_replay_size, num_envs)

        # If needed, roll the buffer to make sure there's enough space to fit
        # `update` after the current position.
        position = buffer_state.insert_position
        roll = jnp.minimum(0, len(data) - position - len(update))
        data = jax.lax.cond(roll, lambda: jnp.roll(data, roll, axis=0), lambda: data)
        rewards = jax.lax.cond(roll, lambda: jnp.roll(rewards, roll, axis=0), lambda: rewards)
        position = position + roll

        # Update the buffer and the control numbers.
        data = jax.lax.dynamic_update_slice_in_dim(data, update, position, axis=0)
        rewards = jax.lax.dynamic_update_slice_in_dim(rewards, update_rewards, position, axis=0)
        position = (position + len(update)) % (len(data) + 1)    # so whenever roll happens, position becomes len(data), else it is increased by len(update), what is the use of doing % (len(data) + 1)??
        sample_position = jnp.maximum(0, buffer_state.sample_position + roll) #what is the use of this line? sample_position always remains 0 as roll can never be positive

        return buffer_state.replace(
            data=data,
            rewards=rewards,
            insert_position=position,
            sample_position=sample_position,
        )

    def sample(self, buffer_state):
        """Sample a batch of data."""
        self.check_can_sample(buffer_state, 1)
        return self.sample_internal(buffer_state)

    def sample_internal(self, buffer_state):
        if buffer_state.data.shape != self._data_shape:
            raise ValueError(
                f"Data shape expected by the replay buffer ({self._data_shape}) does "
                f"not match the shape of the buffer state ({buffer_state.data.shape})"
            )
        key, sample_key, shuffle_key = jax.random.split(buffer_state.key, 3)
        # Note: this is the number of envs to sample but it can be modified if there is OOM
        shape = self.num_envs

        # Sampling envs idxs
        envs_idxs = jax.random.choice(sample_key, jnp.arange(self.num_envs), shape=(shape,), replace=False)

        @functools.partial(jax.jit, static_argnames=("rows", "cols"))
        def create_prioritized_matrix(rows, cols, rewards, envs_idxs, rng_key):
            # rewards: (buffer_size, num_envs)
            # envs_idxs: (rows,) indices of envs to sample from
            
            rng_key, subkey = jax.random.split(rng_key)
            
            # Select rewards for the chosen envs: (buffer_size, rows)
            # We transpose to (rows, buffer_size) for vmap-friendly batch sampling
            selected_rewards = rewards[:, envs_idxs].T  
            
            # Mask out invalid (empty) slots
            # Slots initialized with -1e9 are invalid. 
            # We use a threshold of -1e8 just to be safe.
            valid_mask = selected_rewards > -1e8
            
            # Compute logits for sampling
            # Higher reward = higher probability
            # We add a large negative value to invalid slots to ensure they have ~0 probability
            logits = selected_rewards
            logits = jnp.where(valid_mask, logits, -1e9)
            
            # Apply temperature to control prioritization strength (optional, default 1.0 for now)
            # Higher temp -> more uniform, Lower temp -> more greedy
            temperature = 1.0 
            logits = logits / temperature
            
            # Sample time indices for each env using vmap
            # logits: (num_envs, buffer_size)
            # rng_keys: (num_envs,)
            rng_keys = jax.random.split(subkey, rows)
            
            def sample_per_env(key, lg):
                # lg: (buffer_size,)
                # Check if there are any valid logits
                valid_any = jnp.any(lg > -1e8)
                
                # If no valid logits (buffer might be empty or all filtered), fallback to uniform
                # But since we initialized with -1e9, we just sample uniformly from all indices
                # if nothing is valid. However, insert_position usually guarantees some valid data.
                # To be safe, we use a Safe Categorical or fallback.
                
                # Using Gumbel-Max trick or jax.random.categorical
                # shape=(cols,) -> (sample_batch_size,)
                return jax.random.categorical(key, lg, shape=(cols,))

            time_indices = jax.vmap(sample_per_env)(rng_keys, logits)
            
            return time_indices

        @jax.jit
        def create_batch(arr_2d, indices):
            return jnp.take(arr_2d, indices, axis=0, mode="wrap")

        create_batch_vmaped = jax.vmap(create_batch, in_axes=(0, 0))

        # Use prioritized sampling
        # time_indices: (num_envs, sample_batch_size)
        time_indices = create_prioritized_matrix(
            rows=shape,
            cols=self._sample_batch_size,
            rewards=buffer_state.rewards,
            envs_idxs=envs_idxs,
            rng_key=sample_key
        )
        
        # Gather data using prioritized indices
        # data_swapped: (num_envs, max_replay_size, data_size)
        data_swapped = buffer_state.data[:, envs_idxs, :].swapaxes(0, 1)
        
        # batch: (num_envs, sample_batch_size, data_size)
        batch = create_batch_vmaped(data_swapped, time_indices)
        
        if self._sample_batch_size == 1:
             batch = jnp.squeeze(batch, axis=1)

        return buffer_state.replace(key=key), self._unflatten_fn(batch)

    @staticmethod
    @functools.partial(jax.jit, static_argnames=("buffer_config"))
    def flatten_crl_fn(buffer_config, transition, sample_key):

        gamma, obs_dim, goal_start_idx, goal_end_idx, reward_beta = buffer_config

        # Because it's vmaped transition.obs.shape is of shape (episode_len, obs_dim)
        seq_len = transition.observation.shape[0]
        arrangement = jnp.arange(seq_len)
        is_future_mask = jnp.array(arrangement[:, None] < arrangement[None], dtype=jnp.float32) # upper triangular matrix of shape seq_len, seq_len where all non-zero entries are 1
        discount = gamma ** jnp.array(arrangement[None] - arrangement[:, None], dtype=jnp.float32)        
        probs = is_future_mask * discount  

        # probs is an upper triangular matrix of shape seq_len, seq_len of the form:
        #    [[0.        , 0.99      , 0.98010004, 0.970299  , 0.960596 ],
        #    [0.        , 0.        , 0.99      , 0.98010004, 0.970299  ],
        #    [0.        , 0.        , 0.        , 0.99      , 0.98010004],
        #    [0.        , 0.        , 0.        , 0.        , 0.99      ],
        #    [0.        , 0.        , 0.        , 0.        , 0.        ]]
        # assuming seq_len = 5
        # the same result can be obtained using probs = is_future_mask * (gamma ** jnp.cumsum(is_future_mask, axis=-1))
        
        single_trajectories = jnp.concatenate(
            [transition.extras["state_extras"]["seed"][:, jnp.newaxis].T] * seq_len, axis=0
        )
        # array of seq_len x seq_len where a row is an array of seeds that correspond to the episode index from which that time-step was collected
        # timesteps collected from the same episode will have the same seed. All rows of the single_trajectories are same.

        probs = probs * jnp.equal(single_trajectories, single_trajectories.T) + jnp.eye(seq_len) * 1e-5
        #ith row of probs will be non zero only for time indices that 
        # 1) are greater than i
        # 2) have the same seed as the ith time index
        
        # ===== REWARD-WEIGHTED GOAL SAMPLING =====
        # For TSP, reward = -distance, so higher reward means shorter distance
        # We want to sample goals from better (higher reward) trajectories more often
        # 
        # Compute cumulative future reward for each timestep
        # cumsum_future[i] = sum of rewards from i to end
        rewards = transition.reward  # (seq_len,)
        cumsum_future = jnp.cumsum(rewards[::-1])[::-1]  # Reverse cumsum gives future sum
        
        # Normalize rewards to [0, 1] for weighting (higher is better)
        # For TSP: rewards are negative, so we shift and scale
        reward_min = jnp.min(cumsum_future)
        reward_max = jnp.max(cumsum_future)
        reward_range = jnp.maximum(reward_max - reward_min, 1e-6)
        normalized_rewards = (cumsum_future - reward_min) / reward_range  # [0, 1]
        
        # Apply reward weighting: broadcast to (seq_len, seq_len) for each row
        # Each row i samples from future timesteps, weighted by their cumulative reward
        reward_weights = normalized_rewards[None, :]  # (1, seq_len)
        
        # Multiply probs by exp(beta * normalized_reward) to bias towards better goals
        # normalized_rewards is in [0, 1].
        probs = probs * jnp.exp(reward_beta * normalized_rewards[None, :])
        # ===== END REWARD-WEIGHTED GOAL SAMPLING =====

        goal_index = jax.random.categorical(sample_key, jnp.log(probs + 1e-10))
        future_state = jnp.take(transition.observation, goal_index[:-1], axis=0) #the last goal_index cannot be considered as there is no future.  
        future_action = jnp.take(transition.action, goal_index[:-1], axis=0)
        goal = future_state[:, goal_start_idx : goal_end_idx]
        
        # Compute cumulative reward from current step to future goal step
        # cumsum[j] - cumsum[i] = sum of rewards from i to j-1
        # We want sum from i to goal_index[i] (inclusive), so we use cumsum[goal_index[i]+1] - cumsum[i]
        cumsum_rewards = jnp.concatenate([jnp.array([0.0]), jnp.cumsum(rewards)])  # (seq_len + 1,)
        current_cumsum = cumsum_rewards[:-2]  # cumsum at each timestep i, shape (seq_len-1,)
        future_cumsum = cumsum_rewards[goal_index[:-1] + 1]  # cumsum up to goal_index (inclusive)
        future_cumsum_reward = future_cumsum - current_cumsum  # Reward from i to goal_index[i]
        
        # New structure: Obs IS the state. Goal is implicit (hindsight).
        # So we extract the full observation as state.
        future_state = future_state[:, :obs_dim]
        state = transition.observation[:-1, :obs_dim]
        
        new_obs = jnp.concatenate([state, goal], axis=1) 
        # BASICALLY HERE, for each state in the 1000 time-steps, we are creating a new observation by 
        # appending the goal to the state (where the goal is extracted from the future state, which
        # is sampled with geometric of gamma of the same trajectory)

        extras = {
            "policy_extras": {},
            "state_extras": {
                "truncation": jnp.squeeze(transition.extras["state_extras"]["truncation"][:-1]),
                "seed": jnp.squeeze(transition.extras["state_extras"]["seed"][:-1]),
            },
            "state": state,
            "future_state": future_state,
            "future_action": future_action,
            "future_cumsum_reward": future_cumsum_reward,  # Cumulative reward to reach the goal
        }

        return transition._replace(
            observation=jnp.squeeze(new_obs),   #this has shape (num_envs, episode_length-1, obs_size)
            action=jnp.squeeze(transition.action[:-1]),
            reward=jnp.squeeze(transition.reward[:-1]),
            discount=jnp.squeeze(transition.discount[:-1]),
            extras=extras,
        )
    
    def size(self, buffer_state: ReplayBufferState) -> int:
        return (
            buffer_state.insert_position - buffer_state.sample_position
        )