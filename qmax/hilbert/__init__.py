from jax import random, vmap
from jax.random import PRNGKey
from jax import numpy as jnp
from jax.numpy import ndarray
from .abstract import AbstractHilbert
from .discrete import Spin, Fermion, Boson
from .continuous import Particle

def init_samples(hilbert: AbstractHilbert, key: PRNGKey, batch_size: int) -> ndarray:
    """
    Generates a batch of valid random samples for a given Hilbert space.
    """
    if isinstance(hilbert, Spin):
        # Generates random samples with values +S and -S
        return random.choice(key, jnp.array([-hilbert.S, hilbert.S]), shape=(batch_size, *hilbert.shape))

    elif isinstance(hilbert, Fermion):
        # Generates valid fermion configurations with a fixed number of up/down electrons.
        # We represent spin-up as 1, spin-down as -1, and empty as 0.
        n_empty = hilbert.N_sites - hilbert.N_up - hilbert.N_down
        if n_empty < 0:
            raise ValueError(f"N_up ({hilbert.N_up}) + N_down ({hilbert.N_down}) cannot exceed N_sites ({hilbert.N_sites})")

        # Create a prototype configuration for a single sample
        prototype = jnp.concatenate([
            jnp.ones(hilbert.N_up, dtype=jnp.int32),
            -jnp.ones(hilbert.N_down, dtype=jnp.int32),
            jnp.zeros(n_empty, dtype=jnp.int32)
        ])

        # To generate a batch of unique random configurations, we vmap the permutation function.
        # We need a unique key for each element in the batch.
        keys = random.split(key, batch_size)

        # The function to vmap takes one key and shuffles the prototype.
        shuffle_fn = lambda k: random.permutation(k, prototype)

        return vmap(shuffle_fn)(keys)

    elif isinstance(hilbert, Boson):
        # Generates random configurations with up to N_max bosons per site.
        return random.randint(key, 0, hilbert.N_max + 1, shape=(batch_size, *hilbert.shape))

    elif isinstance(hilbert, Particle):
        # Generates normally distributed random positions for particles.
        return random.normal(key, shape=(batch_size, *hilbert.shape))

    else:
        raise TypeError(f"Unsupported Hilbert space type: {type(hilbert)}")
