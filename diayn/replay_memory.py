"""Functional JAX replay buffer for use inside jax.lax.scan."""

import jax
import jax.numpy as jnp
import flax


@flax.struct.dataclass
class BufferState:
    obs: jnp.ndarray
    action: jnp.ndarray
    next_obs: jnp.ndarray
    skill: jnp.ndarray
    done: jnp.ndarray
    episode_id: jnp.ndarray
    timestep: jnp.ndarray
    global_t: jnp.ndarray
    size: jnp.ndarray
    ptr: jnp.ndarray


class ReplayBuffer:
    def __init__(self, obs_dim: int, action_dim: int, max_size: int, batch_size: int, num_envs: int):
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.max_size = max_size
        self.batch_size = batch_size
        self.num_envs = num_envs

    def init(self) -> BufferState:
        return BufferState(
            obs=jnp.zeros((self.max_size, self.obs_dim)),
            action=jnp.zeros((self.max_size, self.action_dim)),
            next_obs=jnp.zeros((self.max_size, self.obs_dim)),
            skill=jnp.zeros(self.max_size, dtype=jnp.int32),
            done=jnp.zeros(self.max_size),
            episode_id=jnp.full((self.max_size,), -1, dtype=jnp.int32),
            timestep=jnp.zeros(self.max_size, dtype=jnp.int32),
            global_t=jnp.zeros(self.max_size, dtype=jnp.int32),
            size=jnp.int32(0),
            ptr=jnp.int32(0),
        )

    def insert(self, state: BufferState, obs, action, next_obs, skill, done,
               episode_id, timestep) -> BufferState:
        n = obs.shape[0]
        idx = (state.ptr + jnp.arange(n)) % self.max_size
        global_t = state.global_t.at[idx].set(state.ptr + jnp.arange(n))
        return state.replace(
            obs=state.obs.at[idx].set(obs),
            action=state.action.at[idx].set(action),
            next_obs=state.next_obs.at[idx].set(next_obs),
            skill=state.skill.at[idx].set(skill),
            done=state.done.at[idx].set(done),
            episode_id=state.episode_id.at[idx].set(episode_id),
            timestep=state.timestep.at[idx].set(timestep),
            global_t=global_t,
            ptr=(state.ptr + n) % self.max_size,
            size=jnp.minimum(state.size + n, self.max_size),
        )

    def sample(self, state: BufferState, key):
        idx = jax.random.randint(key, (self.batch_size,), 0, state.size)
        return {
            "obs": state.obs[idx],
            "action": state.action[idx],
            "next_obs": state.next_obs[idx],
            "skill": state.skill[idx],
            "done": state.done[idx],
        }

    def sample_with_future(self, state: BufferState, key, window: int, gamma: float = 0.99):
        k_idx, k_off, k_fallback = jax.random.split(key, 3)
        idx = jax.random.randint(k_idx, (self.batch_size,), 0, state.size)

        u = jax.random.uniform(k_off, (self.batch_size,), minval=1e-6, maxval=1.0)
        offsets = jnp.ceil(jnp.log(u) / jnp.log(gamma)).astype(jnp.int32)
        offsets = jnp.clip(offsets, 1, window)

        future_idx = (idx + offsets * self.num_envs) % self.max_size

        same_ep = state.episode_id[future_idx] == state.episode_id[idx]
        written = state.episode_id[future_idx] >= 0
        later = state.global_t[future_idx] > state.global_t[idx]
        valid = same_ep & written & later

        fallback_future = state.next_obs[idx]
        real_future = state.obs[future_idx]
        future_obs = jnp.where(valid[:, None], real_future, fallback_future)

        return {
            "obs": state.obs[idx],
            "action": state.action[idx],
            "next_obs": state.next_obs[idx],
            "skill": state.skill[idx],
            "done": state.done[idx],
            "future_obs": future_obs,
            "valid_future": valid.astype(jnp.float32),
            "offsets": offsets,
        }
