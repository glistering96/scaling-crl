import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Callable, Optional

class TSPEncoder(nn.Module):
    """
    Transformer-based Encoder for TSP.
    Encodes the city coordinates and state (visited, current) into node embeddings.
    """
    num_cities: int
    embed_dim: int = 128
    num_heads: int = 4
    num_layers: int = 3
    feedforward_dim: int = 512
    dropout_rate: float = 0.1
    
    @nn.compact
    def __call__(self, obs: jnp.ndarray, train: bool = True):
        """
        Args:
            obs: (Batch, ObsDim) or (ObsDim,)
            train: bool, whether in training mode (for dropout)
            
        Returns:
            node_embeddings: (Batch, NumCities, EmbedDim)
            graph_embedding: (Batch, EmbedDim) - pooled representation
        """
        # Handle unbatched input
        is_batched = obs.ndim > 1
        if not is_batched:
            obs = obs[None, ...]
            
        batch_size = obs.shape[0]
        n = self.num_cities
        
        # Parse observation
        # Obs structure: [coords(2n), action_mask(n), visited(n), current_idx(1)]
        coords_end = 2 * n
        mask_end = coords_end + n
        visited_end = mask_end + n
        
        coords_flat = obs[:, :coords_end]
        # action_mask = obs[:, coords_end:mask_end] # Not strictly needed for encoding geometric structure
        visited = obs[:, mask_end:visited_end]
        current_idx = obs[:, visited_end].astype(jnp.int32)
        
        # Reshape coords to (Batch, N, 2)
        coords = coords_flat.reshape(batch_size, n, 2)
        
        # Initial Embeddings
        # 1. Coordinate Embedding
        coord_embed = nn.Dense(self.embed_dim)(coords) # (B, N, E)
        
        # 2. State Embedding (Visited Status)
        # Expand visited to (B, N, 1) and project
        visited_embed = nn.Dense(self.embed_dim)(visited[..., None]) # (B, N, E)
        
        # 3. Current Position Embedding
        # Create a one-hot for current city
        current_one_hot = jax.nn.one_hot(current_idx, n) # (B, N)
        current_embed = nn.Dense(self.embed_dim)(current_one_hot[..., None]) # (B, N, E)
        
        # Combine embeddings
        # Input to transformer: Coords + Visited + IsCurrent
        x = coord_embed + visited_embed + current_embed
        
        # Transformer Layers
        for _ in range(self.num_layers):
            # Attention Block
            res = x
            x = nn.LayerNorm()(x)
            x = nn.MultiHeadDotProductAttention(
                num_heads=self.num_heads,
                qkv_features=self.embed_dim,
                out_features=self.embed_dim,
                dropout_rate=self.dropout_rate
            )(x, x, deterministic=not train)
            x = x + res
            
            # Feedforward Block
            res = x
            x = nn.LayerNorm()(x)
            x = nn.Dense(self.feedforward_dim)(x)
            x = nn.relu(x)
            x = nn.Dense(self.embed_dim)(x)
            x = nn.Dropout(rate=self.dropout_rate, deterministic=not train)(x)
            x = x + res
            
        # Node embeddings: (Batch, N, E)
        node_embeddings = x
        
        # Graph embedding: Mean pooling
        graph_embedding = jnp.mean(node_embeddings, axis=1)
        
        if not is_batched:
            node_embeddings = node_embeddings[0]
            graph_embedding = graph_embedding[0]
            
        return node_embeddings, graph_embedding

# --- Data Augmentation Functions ---

def rotate_coords(coords: jnp.ndarray, theta: float) -> jnp.ndarray:
    """Rotates 2D coordinates by theta."""
    # coords: (N, 2)
    c, s = jnp.cos(theta), jnp.sin(theta)
    rotation_matrix = jnp.array([[c, -s], [s, c]])
    return jnp.dot(coords, rotation_matrix)

def flip_coords(coords: jnp.ndarray, axis: int) -> jnp.ndarray:
    """Flips coordinates along x (axis=0) or y (axis=1)."""
    # Actually for (x,y), flipping x means (-x, y). 
    # Just multiplying the column by -1.
    multiplier = jnp.ones(2)
    multiplier = multiplier.at[axis].set(-1.0)
    return coords * multiplier

def scale_coords(coords: jnp.ndarray, scale: float) -> jnp.ndarray:
    """Scales coordinates."""
    return coords * scale

def augment_tsp_obs(obs: jnp.ndarray, key: jax.Array, num_cities: int) -> jnp.ndarray:
    """
    Applies random geometric augmentation to a single TSP observation.
    Args:
        obs: (ObsDim,) flattened observation
        key: JAX random key
        num_cities: int
    Returns:
        aug_obs: (ObsDim,) augmented observation
    """
    # Parse obs
    coords_len = 2 * num_cities
    coords_flat = obs[:coords_len]
    rest = obs[coords_len:]
    
    coords = coords_flat.reshape(num_cities, 2)
    
    # Split keys
    k1, k2, k3, k4 = jax.random.split(key, 4)
    
    # Random Rotation
    theta = jax.random.uniform(k1, minval=0, maxval=2*jnp.pi)
    coords = rotate_coords(coords, theta)
    
    # Random Flip (prob 0.5)
    do_flip = jax.random.bernoulli(k2, 0.5)
    axis = jax.random.randint(k3, shape=(), minval=0, maxval=2)
    coords = jax.lax.cond(do_flip, lambda c: flip_coords(c, axis), lambda c: c, coords)
    
    # Random Scale (0.8 ~ 1.2) - Optional/Careful as it changes distances
    # But for "Optimal Adjacency", relative proximity matters.
    # The user manual mentioned "Scale".
    scale = jax.random.uniform(k4, minval=0.8, maxval=1.2)
    coords = scale_coords(coords, scale)
    
    # Reconstruct obs
    coords_flat_aug = coords.reshape(-1)
    aug_obs = jnp.concatenate([coords_flat_aug, rest])
    
    return aug_obs

def batch_augment_tsp_obs(obs_batch: jnp.ndarray, key: jax.Array, num_cities: int) -> jnp.ndarray:
    """Batched version of augment_tsp_obs."""
    batch_size = obs_batch.shape[0]
    keys = jax.random.split(key, batch_size)
    return jax.vmap(augment_tsp_obs, in_axes=(0, 0, None))(obs_batch, keys, num_cities)

class TSPActorHead(nn.Module):
    """
     Actor head for TSP.
     Inputs: Node embeddings (B, N, E)
     Outputs: Logits (B, N)
    """
    @nn.compact
    def __call__(self, node_embeddings: jnp.ndarray, mask: Optional[jnp.ndarray] = None):
        # Simple projection to scalar for each node
        # (B, N, E) -> (B, N, 1) -> (B, N)
        logits = nn.Dense(1)(node_embeddings).squeeze(-1)

        if mask is not None:
            # mask: (B, N) where 1 means invalid/visited
            # Apply large negative value to invalid actions
            logits = logits - mask * 1e10

        return logits

class TSPCriticHead(nn.Module):
    """
    Critic head for TSP.
    Inputs: Node embeddings (B, N, E), Graph embedding (B, E), Action (B,) or (B, N) one-hot
    Outputs: Value (B,) or Embedding for Q-calc
    """
    hidden_dim: int = 256
    
    @nn.compact
    def __call__(self, node_embeddings: jnp.ndarray, graph_embedding: jnp.ndarray, action: jnp.ndarray):
        # Action is either index (B,) or one-hot (B, N) or probabilities (B, N)
        # If discrete action in RL loop usually passed as one-hot or probabilities to critic?
        # In this repo, DiscreteActor output is sampled index, but actor_step passes actions_for_env which is softmax.
        # But SA_encoder takes s and a.
        # a in train.py for discrete is Softmax (B, N).
        
        # We can compute "Action Embedding" by weighted sum of node embeddings
        # action_embed = sum(node_embeds * action_probs, axis=1)
        
        # Ensure action has shape (B, N) or (B, N, 1)
        if action.ndim == 1: # Index
             action = jax.nn.one_hot(action, node_embeddings.shape[1])
             
        if action.ndim == 2:
             action_probs = action[..., None] # (B, N, 1)
        else:
             action_probs = action

        action_embed = jnp.sum(node_embeddings * action_probs, axis=1) # (B, E)
        
        # Combine graph context and action
        x = jnp.concatenate([graph_embedding, action_embed], axis=-1)
        
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)
        x = nn.Dense(64)(x) # Output dimension matching generic SA_encoder
        return x


class TSPGoalEncoder(nn.Module):
    """
    Goal encoder for TSP that uses node embeddings ordered by visit_order.
    
    Instead of encoding raw visit indices, this encoder:
    1. Takes node embeddings (B, N, E) and goal (B, N+1) = [visit_order, distance]
    2. Gathers embeddings in visit order
    3. Concatenates distance info for reward-conditioning
    4. Processes the sequence to produce goal representation (B, 64)
    
    This preserves geometry information and allows generalization across problem sizes.
    """
    hidden_dim: int = 256
    num_heads: int = 4
    
    @nn.compact
    def __call__(self, node_embeddings: jnp.ndarray, goal: jnp.ndarray):
        """
        Args:
            node_embeddings: (B, N, E) node embeddings from TSPEncoder
            goal: (B, N+1) = [visit_order (N), normalized_distance (1)]
        
        Returns:
            goal_repr: (B, 64) goal representation
        """
        batch_size = node_embeddings.shape[0]
        num_cities = node_embeddings.shape[1]
        embed_dim = node_embeddings.shape[2]
        
        # Parse goal: [visit_order (N), normalized_distance (1)]
        visit_order = goal[:, :-1]  # (B, N)
        normalized_distance = goal[:, -1:]  # (B, 1)
        
        # Convert normalized visit_order back to indices
        # visit_order was normalized as (idx + 1) / num_cities
        # So actual_idx = visit_order * num_cities - 1
        visit_indices = (visit_order * num_cities - 1).astype(jnp.int32)
        
        # Mask for visited cities (visit_order > 0 means visited)
        visited_mask = visit_order > 0  # (B, N)
        
        # Gather node embeddings in visit order
        # For each batch, reorder node_embeddings based on visit_indices
        def gather_ordered(node_emb, indices, mask):
            # indices: (N,), mask: (N,), node_emb: (N, E)
            # Clamp indices to valid range
            safe_indices = jnp.clip(indices, 0, num_cities - 1)
            ordered_emb = node_emb[safe_indices]  # (N, E)
            # Zero out unvisited positions
            ordered_emb = ordered_emb * mask[:, None]
            return ordered_emb
        
        ordered_embeddings = jax.vmap(gather_ordered)(node_embeddings, visit_indices, visited_mask)
        # ordered_embeddings: (B, N, E)
        
        # Add positional encoding for visit order
        positions = jnp.arange(num_cities)[None, :, None]  # (1, N, 1)
        pos_embed = nn.Dense(embed_dim)(positions / num_cities)  # Normalize position
        ordered_embeddings = ordered_embeddings + pos_embed
        
        # Self-attention over the ordered sequence
        x = nn.LayerNorm()(ordered_embeddings)
        x = nn.MultiHeadDotProductAttention(
            num_heads=self.num_heads,
            qkv_features=embed_dim,
            out_features=embed_dim
        )(x, x)
        x = ordered_embeddings + x  # Residual
        
        # Mask-weighted mean pooling (only average over visited cities)
        visited_count = jnp.sum(visited_mask, axis=1, keepdims=True) + 1e-6  # (B, 1)
        pooled = jnp.sum(x * visited_mask[:, :, None], axis=1) / visited_count  # (B, E)
        
        # Concatenate distance for reward-conditioning
        # Lower distance is better, so we include it to condition on quality
        pooled_with_distance = jnp.concatenate([pooled, normalized_distance], axis=-1)  # (B, E+1)
        
        # Project to goal representation
        x = nn.Dense(self.hidden_dim)(pooled_with_distance)
        x = nn.relu(x)
        x = nn.Dense(self.hidden_dim)(x)
        x = nn.relu(x)
        x = nn.Dense(64)(x)  # Match SA_encoder output dim
        
        return x

