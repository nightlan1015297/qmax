# This module defines the interface for variational ansatz (wavefunction models).
# An ansatz is defined by a convention rather than a strict class hierarchy.
# It consists of a pair of:
#
# 1. params: A JAX PyTree containing all the trainable parameters of the wavefunction.
#
# 2. apply_fn: A pure Python function with the signature:
#       apply_fn(params: PyTree, samples: Array) -> Array
#
#    - `params`: The PyTree of wavefunction parameters. The function is responsible
#      for selecting the relevant sub-tree it needs.
#    - `samples`: A JAX array of particle/spin configurations with shape
#      (batch_size, *hilbert.shape).
#
#    - Returns: A JAX array of log_psi values, representing the logarithm of the
#      wavefunction amplitude for each sample. The output should have shape
#      (batch_size,) and a dtype of jnp.complex64 or jnp.float32.
from typing import Callable, Any
from jax.numpy import ndarray

# A type alias for the apply function for clarity.
AnsatzApply = Callable[[Any, ndarray], ndarray]
