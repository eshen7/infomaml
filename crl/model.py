"""Skill-conditioned contrastive critic for InfoMAML.

Learns f*(s, a, s_f, z) = -0.5 * ||phi(s, a, z) - psi(s_f)||^2,
approximating log rho^{pi_z}(s_f | s, a) / rho(s_f) via InfoNCE.
"""

import flax.linen as nn
import jax
import jax.numpy as jnp
from flax.linen.initializers import variance_scaling


class Encoder(nn.Module):
    repr_dim: int = 64
    hidden_dim: int = 256
    depth: int = 2

    @nn.compact
    def __call__(self, x: jnp.ndarray) -> jnp.ndarray:
        init = variance_scaling(1 / 3, "fan_in", "uniform")
        for _ in range(self.depth):
            x = nn.Dense(self.hidden_dim, kernel_init=init, bias_init=nn.initializers.zeros)(x)
            x = nn.swish(x)
        x = nn.Dense(self.repr_dim, kernel_init=init, bias_init=nn.initializers.zeros)(x)
        return x


class ContrastiveCritic(nn.Module):
    """Skill-conditioned contrastive critic.

    phi takes (obs, action, scaled skill one-hot).
    psi takes future obs.
    Score is -0.5 * ||phi - psi||^2.
    """

    n_skills: int
    skill_scale: float = 10.0
    repr_dim: int = 64
    hidden_dim: int = 256
    depth: int = 2

    def setup(self):
        self.sa_encoder = Encoder(repr_dim=self.repr_dim, hidden_dim=self.hidden_dim, depth=self.depth)
        self.g_encoder = Encoder(repr_dim=self.repr_dim, hidden_dim=self.hidden_dim, depth=self.depth)

    def phi(self, obs: jnp.ndarray, action: jnp.ndarray, skill: jnp.ndarray) -> jnp.ndarray:
        one_hot = jax.nn.one_hot(skill, self.n_skills) * self.skill_scale
        x = jnp.concatenate([obs, action, one_hot], axis=-1)
        return self.sa_encoder(x)

    def psi(self, future_obs: jnp.ndarray) -> jnp.ndarray:
        return self.g_encoder(future_obs)

    def __call__(self, obs, action, skill, future_obs):
        return self.phi(obs, action, skill), self.psi(future_obs)

    @staticmethod
    def score(sa_repr: jnp.ndarray, g_repr: jnp.ndarray) -> jnp.ndarray:
        """Pairwise scores. sa_repr (B, d), g_repr (B, d) -> logits (B, B)."""
        diff = sa_repr[:, None, :] - g_repr[None, :, :]
        return -0.5 * jnp.sum(diff * diff, axis=-1)
