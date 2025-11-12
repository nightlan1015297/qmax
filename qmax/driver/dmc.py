from flax.struct import dataclass
from typing import Any, Callable, Tuple
import jax
import jax.numpy as jnp
from jax.numpy import ndarray

from qmax.ansatz import AnsatzApply
from qmax.operator import LocalEnergyFn

@dataclass
class DMCState:
    """Holds the state of the Diffusion Monte Carlo simulation."""
    walkers: ndarray
    weights: ndarray
    log_psi: ndarray
    E_T: float
    step: int
    rng_key: jax.random.PRNGKey

def create_drift_fn(log_psi_apply: AnsatzApply, tau: float) -> Callable:
    """Creates the drift force function."""
    grad_log_psi_fn = jax.grad(log_psi_apply, argnums=1)

    def _drift_fn_internal(params: Any, samples: ndarray) -> ndarray:
        """Internal implementation of the drift force calculation."""
        drift_vmap = jax.vmap(grad_log_psi_fn, in_axes=(None, 0), out_axes=0)
        return 2.0 * drift_vmap(params, samples)

    return jax.jit(_drift_fn_internal, static_argnames=('log_psi_apply',))

def _step_internal(
    state: DMCState,
    local_energy_fn: LocalEnergyFn,
    drift_fn: Callable,
    params: Any,
    tau: float,
    max_population: int = 2000
) -> Tuple[DMCState, Any]:
    """Internal implementation of a DMC step."""
    key, key_diffuse, key_resample = jax.random.split(state.rng_key, 3)
    n_walkers = state.walkers.shape[0]

    drift = drift_fn(params, state.walkers) * tau
    diffusion = jax.random.normal(key_diffuse, state.walkers.shape) * jnp.sqrt(tau)
    new_walkers = state.walkers + drift + diffusion

    E_loc = local_energy_fn(params, new_walkers)
    new_weights = state.weights * jnp.exp(- (E_loc - state.E_T) * tau)

    total_weight = jnp.sum(new_weights)
    target_population = n_walkers

    offspring = jnp.floor(new_weights + jax.random.uniform(key_resample, new_weights.shape))
    offspring = jnp.minimum(offspring, 10).astype(jnp.int32)

    resampled_walkers = jnp.repeat(new_walkers, offspring, axis=0, total_repeat_length=max_population)

    n_resampled = resampled_walkers.shape[0]

    def pad_fn(x):
        pad_width = ((0, target_population - n_resampled),) + ((0,0),) * (x.ndim - 1)
        return jnp.pad(x, pad_width, 'edge')

    final_walkers = jax.lax.cond(
        n_resampled < target_population, pad_fn, lambda x: x[:target_population], resampled_walkers
    )

    new_E_T = state.E_T + 0.1 * jnp.log(total_weight / n_walkers) / tau

    new_state = state.replace(
        walkers=final_walkers, weights=jnp.ones(target_population), E_T=new_E_T,
        step=state.step + 1, rng_key=key
    )

    metrics = {
        'energy_estimate': new_E_T, 'population': n_resampled, 'total_weight': total_weight
    }

    return new_state, metrics

# Explicitly JIT the internal step function
step = jax.jit(_step_internal, static_argnames=('local_energy_fn', 'drift_fn', 'tau', 'max_population'))
