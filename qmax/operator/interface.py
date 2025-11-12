# This module defines the interface for Hamiltonians and other quantum observables.
# The core of the interface is a user-defined pure function for the "local energy",
# which is the result of applying the Hamiltonian to the wavefunction at a given sample.
#
# The user must provide a function with the following signature:
#
#   local_energy_fn(params: PyTree, samples: Array) -> Array
#
# - `params`: The *entire* PyTree of trainable parameters. This allows the
#   Hamiltonian itself to have trainable parameters (e.g., coupling constants).
# - `samples`: A JAX array of particle/spin configurations with shape
#   (batch_size, *hilbert.shape).
#
# - Returns: A JAX array of local energy values, E_loc = (H_psi / psi).
#   The output should have shape (batch_size,) and a dtype of jnp.complex64
#   (or jnp.float32 if the Hamiltonian and wavefunction are purely real).
#
# This function is the primary way users customize the physics of their system.
# Qmax provides helper functions in `qmax.operator.continuous` and
# `qmax.operator.discrete` to construct this function for common Hamiltonians.
from typing import Callable, Any
from jax.numpy import ndarray

# A type alias for the local energy function for clarity.
LocalEnergyFn = Callable[[Any, ndarray], ndarray]
