from flax.struct import dataclass
from typing import Any, Callable, Tuple
import jax
import jax.numpy as jnp
from jax.numpy import ndarray
import optax

from qmax.ansatz import AnsatzApply
from qmax.operator import LocalEnergyFn
from qmax.sampler.metropolis import MetropolisState
from qmax.sampler.rules import AbstractRule

@dataclass
class VMCState:
    """Holds the entire state of the VMC optimization loop."""
    params: Any
    sampler_state: MetropolisState
    optimizer_state: Any
    step: int
    rng_key: jax.random.PRNGKey

def create_loss_and_grad(log_psi_apply: AnsatzApply, local_energy_fn: LocalEnergyFn) -> Callable:
    """Factory function to create the VMC loss and gradient function."""

    # Create a wrapper for log_psi_apply that handles single samples for jax.grad
    def single_sample_log_psi(params, single_sample):
        # Add a batch dimension, call the user's function, and remove the batch dimension.
        log_psi = log_psi_apply(params, single_sample[jnp.newaxis, ...])
        return log_psi.squeeze(axis=0)

    grad_log_psi_fn = jax.grad(single_sample_log_psi, argnums=0)

    def _vmc_loss_grad_fn_internal(params: Any, samples: ndarray) -> Tuple[Tuple[ndarray, Any], Any]:
        """Internal implementation of the loss and grad calculation."""
        E_loc = local_energy_fn(params, samples)
        E_mean = jnp.mean(E_loc)
        E_var = jnp.var(E_loc)
        stats = {'energy_mean': E_mean, 'energy_var': E_var}
        E_loc_bar = jnp.conjugate(E_loc - E_mean)

        # Vmap the single-sample gradient function over the batch of samples
        O_k_vmap = jax.vmap(grad_log_psi_fn, in_axes=(None, 0), out_axes=0)
        O_k = O_k_vmap(params, samples)

        def grad_leaf_fn(ok_leaf):
            e_loc_expanded = jnp.expand_dims(E_loc_bar, axis=tuple(range(1, ok_leaf.ndim)))
            return 2 * jnp.mean(e_loc_expanded * ok_leaf, axis=0).real

        grad = jax.tree_util.tree_map(grad_leaf_fn, O_k)
        return (E_mean, grad), stats

    return jax.jit(_vmc_loss_grad_fn_internal)

def _step_internal(
    state: VMCState,
    sampler_rule: AbstractRule,
    log_psi_apply: AnsatzApply,
    local_energy_fn: LocalEnergyFn,
    vmc_loss_grad_fn: Callable,
    optimizer: optax.GradientTransformation,
    sampler_steps: int = 1
) -> Tuple[VMCState, Any]:
    """Internal implementation of a VMC step."""
    from qmax.sampler.metropolis import n_steps as run_sampler

    key, key_sampler, _ = jax.random.split(state.rng_key, 3)

    new_sampler_state = run_sampler(
        key_sampler, state.sampler_state, sampler_rule,
        log_psi_apply, state.params, n_steps=sampler_steps
    )
    samples = new_sampler_state.samples

    (E_mean, grad), stats = vmc_loss_grad_fn(state.params, samples)

    updates, new_opt_state = optimizer.update(grad, state.optimizer_state, state.params)
    new_params = optax.apply_updates(state.params, updates)

    new_state = state.replace(
        params=new_params,
        sampler_state=new_sampler_state.replace(log_psi=log_psi_apply(new_params, samples)),
        optimizer_state=new_opt_state,
        step=state.step + 1,
        rng_key=key
    )

    metrics = {
        'energy': E_mean, 'energy_var': stats['energy_var'],
        'acceptance': new_sampler_state.acceptance_rate
    }

    return new_state, metrics

step = jax.jit(_step_internal, static_argnames=(
    'sampler_rule', 'log_psi_apply', 'local_energy_fn',
    'vmc_loss_grad_fn', 'optimizer', 'sampler_steps'
))
