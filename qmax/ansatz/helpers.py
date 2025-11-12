from typing import Callable, Tuple
import flax.linen as nn
from jax.random import PRNGKey
from jax import numpy as jnp
from qmax.hilbert import AbstractHilbert
from .interface import AnsatzApply

def create_flax_ansatz(model: nn.Module, hilbert: AbstractHilbert, key: PRNGKey) -> Tuple[dict, AnsatzApply]:
    """
    Initializes a Flax model and returns the standardized (params, apply_fn) pair.

    Args:
        model: An instance of a flax.linen.Module.
        hilbert: The Hilbert space definition.
        key: A JAX PRNG key for parameter initialization.

    Returns:
        A tuple containing:
        - params: A PyTree with the structure {'wavefunction': model_params}.
        - apply_fn: A function that conforms to the AnsatzApply interface.
    """
    dummy_input = jnp.zeros((1, *hilbert.shape), dtype=hilbert.dtype)
    model_params = model.init(key, dummy_input)['params']

    params = {'wavefunction': model_params}

    def apply_fn(p, s):
        return model.apply({'params': p['wavefunction']}, s)

    return params, apply_fn
