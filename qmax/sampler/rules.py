from flax.struct import dataclass
from jax import random
import jax.numpy as jnp
from jax.numpy import ndarray
from qmax.hilbert import AbstractHilbert, Spin, Particle

@dataclass
class AbstractRule:
    """Base class for MCMC proposal rules."""
    hilbert: AbstractHilbert

    def propose(self, key: random.PRNGKey, samples: ndarray) -> ndarray:
        raise NotImplementedError

@dataclass
class LocalSpinFlip(AbstractRule):
    """Proposes flipping one random spin in each sample."""

    def __post_init__(self):
        if not isinstance(self.hilbert, Spin):
            raise TypeError("LocalSpinFlip rule is only compatible with Spin Hilbert spaces.")

    def propose(self, key: random.PRNGKey, samples: ndarray) -> ndarray:
        """
        Args:
            key: JAX PRNG key.
            samples: Batch of spin configurations, shape (batch_size, N_spins).

        Returns:
            New batch of configurations with one spin flipped per sample.
        """
        batch_size, n_spins = samples.shape

        # Choose one spin to flip for each sample in the batch
        flip_indices = random.randint(key, shape=(batch_size,), minval=0, maxval=n_spins)

        # Create a one-hot mask and flip the chosen spins
        # A simple flip is multiplication by -1 for S=0.5 spins
        flipper = -1.0

        # Build the update matrix
        update_matrix = jnp.zeros_like(samples)
        update_matrix = update_matrix.at[jnp.arange(batch_size), flip_indices].set(flipper)

        # Since samples are e.g. +0.5 or -0.5, we subtract the sample value at the flip index
        # and add the flipped value. This is equivalent to `samples[idx] *= -1`.
        flipped_samples = samples + update_matrix * (2 * samples)

        return flipped_samples

@dataclass
class ContinuousGaussian(AbstractRule):
    """Proposes new positions by adding Gaussian noise."""
    sigma: float = 1.0

    def __post_init__(self):
        if not isinstance(self.hilbert, Particle):
            raise TypeError("ContinuousGaussian rule is only compatible with Particle Hilbert spaces.")

    def propose(self, key: random.PRNGKey, samples: ndarray) -> ndarray:
        """
        Args:
            key: JAX PRNG key.
            samples: Batch of particle positions, shape (batch_size, N, dim).

        Returns:
            New batch of positions with Gaussian noise added.
        """
        noise = random.normal(key, samples.shape) * self.sigma
        return samples + noise
