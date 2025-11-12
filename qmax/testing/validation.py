import jax
import jax.numpy as jnp
from jax.numpy import ndarray
from typing import Callable, Any
import itertools

from qmax.hilbert import AbstractHilbert, Spin
from qmax.ansatz import AnsatzApply
from qmax.operator import LocalEnergyFn

def _get_all_spin_configurations(hilbert: Spin) -> ndarray:
    """Helper to generate all 2^N states for a spin-1/2 system."""
    if not isinstance(hilbert, Spin) or hilbert.S != 0.5:
        raise TypeError("Exact enumeration is only implemented for Spin(S=0.5) hilbert spaces.")
    if hilbert.size > 10:
        raise ValueError(f"Hilbert space size {hilbert.size} is too large for exact enumeration.")

    states = list(itertools.product([-0.5, 0.5], repeat=hilbert.size))
    return jnp.array(states)

def check_vmc_gradient(
    log_psi_apply: AnsatzApply,
    local_energy_fn: LocalEnergyFn,
    params: Any,
    hilbert: AbstractHilbert,
    rtol: float = 1e-5,
    atol: float = 1e-7
):
    """
    A crucial test for VMC. It compares the VMC gradient (evaluated exactly by
    summing over the full Hilbert space) against the exact gradient of the energy.
    """
    all_configs = _get_all_spin_configurations(hilbert)

    # --- 1. Compute the Exact Gradient via AD of the Energy ---
    def exact_energy_fn(p):
        log_psi = log_psi_apply(p, all_configs)
        log_Z = jax.nn.logsumexp(2 * log_psi.real)
        probs = jnp.exp(2 * log_psi.real - log_Z)
        E_locs = local_energy_fn(p, all_configs)
        return jnp.sum(probs * E_locs).real

    exact_grad = jax.grad(exact_energy_fn, argnums=0)(params)

    # --- 2. Compute the VMC Gradient by Exact Summation ---
    # The VMC gradient formula is grad = 2 * Re[ Cov(E_loc, O_k) ].
    # We compute this covariance exactly using weighted sums.

    # Calculate probabilities and exact energy expectation
    log_psi = log_psi_apply(params, all_configs)
    log_Z = jax.nn.logsumexp(2 * log_psi.real)
    probs = jnp.exp(2 * log_psi.real - log_Z)

    E_locs = local_energy_fn(params, all_configs)
    E_mean_exact = jnp.sum(probs * E_locs)

    # Calculate wavefunction gradients (O_k)
    def single_sample_log_psi(p, s):
        return log_psi_apply(p, s[jnp.newaxis, ...]).squeeze(axis=0)

    grad_log_psi_fn = jax.grad(single_sample_log_psi, argnums=0)
    O_k = jax.vmap(grad_log_psi_fn, in_axes=(None, 0), out_axes=0)(params, all_configs)

    # Manually compute the properly weighted covariance
    E_loc_bar = jnp.conjugate(E_locs - E_mean_exact)

    def weighted_grad_leaf_fn(ok_leaf):
        probs_expanded = jnp.expand_dims(probs, axis=tuple(range(1, ok_leaf.ndim)))
        e_loc_expanded = jnp.expand_dims(E_loc_bar, axis=tuple(range(1, ok_leaf.ndim)))
        # Expectation value is sum(probs * ...), not mean(...)
        cov = jnp.sum(probs_expanded * e_loc_expanded * ok_leaf, axis=0)
        return 2 * cov.real

    vmc_grad_exact = jax.tree_util.tree_map(weighted_grad_leaf_fn, O_k)

    # --- 3. Compare the Two Gradients ---
    all_close_results = jax.tree_util.tree_map(
        lambda a, b: jnp.allclose(a, b, rtol=rtol, atol=atol),
        exact_grad, vmc_grad_exact
    )

    is_match = all(jax.tree_util.tree_leaves(all_close_results))

    if not is_match:
        print("Exact Gradient (from AD):", exact_grad)
        print("VMC Gradient (from exact summation):", vmc_grad_exact)

    assert is_match, "VMC gradient does not match the exact analytical gradient."
    print("VMC gradient check passed successfully!")
