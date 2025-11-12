from flax.struct import dataclass
from jax import random, vmap, jit, lax
import jax.numpy as jnp
from jax.numpy import ndarray
from qmax.hilbert import AbstractHilbert
from qmax.ansatz import AnsatzApply
from .rules import AbstractRule
from typing import Any, Callable

@dataclass
class MetropolisState:
    """State of the Metropolis-Hastings sampler."""
    samples: ndarray
    log_psi: ndarray
    acceptance_rate: float
    step: int

def init(key: random.PRNGKey, hilbert: AbstractHilbert, rule: AbstractRule,
         log_psi_apply: AnsatzApply, params: Any, n_chains: int) -> MetropolisState:
    """Initializes the MCMC chains."""
    from qmax.hilbert import init_samples # Avoid circular import
    initial_samples = init_samples(hilbert, key, n_chains)
    initial_log_psi = log_psi_apply(params, initial_samples)

    return MetropolisState(
        samples=initial_samples,
        log_psi=initial_log_psi,
        acceptance_rate=0.0,
        step=0
    )

def _step_internal(key: random.PRNGKey, state: MetropolisState, rule: AbstractRule,
                   log_psi_apply: AnsatzApply, params: Any) -> MetropolisState:
    """Internal implementation of one MCMC step."""
    key_propose, key_accept = random.split(key)

    proposed_samples = rule.propose(key_propose, state.samples)
    proposed_log_psi = log_psi_apply(params, proposed_samples)

    log_prob_ratio = 2 * (proposed_log_psi.real - state.log_psi.real)
    acceptance_prob = jnp.exp(jnp.clip(log_prob_ratio, a_max=0.0))

    uniform_randoms = random.uniform(key_accept, shape=(state.samples.shape[0],))
    accept = uniform_randoms < acceptance_prob

    # Reshape `accept` for broadcasting with `samples`
    # From (batch,) to (batch, 1, 1, ...) to match samples.ndim
    accept_reshaped = accept.reshape(accept.shape[0], *((1,) * (state.samples.ndim - 1)))
    new_samples = jnp.where(accept_reshaped, proposed_samples, state.samples)
    new_log_psi = jnp.where(accept, proposed_log_psi, state.log_psi)

    new_acceptance_rate = jnp.mean(accept)

    return state.replace(
        samples=new_samples,
        log_psi=new_log_psi,
        acceptance_rate=new_acceptance_rate,
        step=state.step + 1
    )

step = jit(_step_internal, static_argnames=('rule', 'log_psi_apply'))

def n_steps(key: random.PRNGKey, state: MetropolisState, rule: AbstractRule,
            log_psi_apply: AnsatzApply, params: Any, n_steps: int) -> MetropolisState:
    """A jax.lax.fori_loop wrapper around `step` for multiple steps."""

    def body_fn(i, val):
        key, current_state = val
        iter_key, key = random.split(key)
        new_state = step(iter_key, current_state, rule, log_psi_apply, params)
        return key, new_state

    _, final_state = lax.fori_loop(0, n_steps, body_fn, (key, state))
    return final_state
