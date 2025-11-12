from flax.struct import dataclass
import jax
import jax.numpy as jnp
from jax.numpy import ndarray
from typing import Callable, Any, List, Tuple
from qmax.hilbert import AbstractHilbert, Spin
from qmax.ansatz import AnsatzApply

@dataclass
class DiscreteOperator:
    """A base class for operators on discrete Hilbert spaces."""
    hilbert: AbstractHilbert
    # Terms and weights are optional for subclasses with specialized get_conn
    terms: List[Tuple[str, List[int]]] = None
    weights: List[float] = None

    def get_conn(self, samples: ndarray) -> Tuple[ndarray, ndarray]:
        """
        Finds all non-zero connected matrix elements for the operator.
        This base implementation is not functional.
        """
        raise NotImplementedError(
            "get_conn must be implemented by a subclass or a generic "
            "Pauli string engine needs to be used."
        )

@dataclass
class Heisenberg1D(DiscreteOperator):
    """
    Operator for the 1D Heisenberg model on a spin-1/2 chain.
    H = J * sum_i (S_i.S_{i+1})
      = J/4 * sum_i (sigma_x sigma_{x+1} + sigma_y sigma_{y+1} + sigma_z sigma_{z+1})
    """
    J: float = 1.0
    periodic: bool = True

    def __post_init__(self):
        if not isinstance(self.hilbert, Spin) or self.hilbert.S != 0.5:
            raise TypeError("Heisenberg1D operator only works with Spin(S=0.5) Hilbert spaces.")

    def get_conn(self, samples: ndarray) -> Tuple[ndarray, ndarray]:
        """
        A vectorized JAX implementation to find connected states and matrix elements.
        It returns a padded output of shape (batch_size, N+1, N) for samples'
        and (batch_size, N+1) for matrix elements.
        """
        batch_size, N = samples.shape
        # Use spin values +/- 1 for easier calculation with Pauli matrices
        spins = samples * 2.0

        # --- Diagonal Part (ZZ terms) ---
        # The matrix element is (J/4) * (sigma_z * sigma_z) = (J/4) * (+/-1) * (+/-1)
        s_rolled = jnp.roll(spins, shift=-1, axis=1)
        diag_mel_per_bond = (self.J / 4.0) * (spins * s_rolled)
        diag_mels = jnp.sum(diag_mel_per_bond, axis=1) # Sum over all bonds

        # --- Off-Diagonal Part (XX + YY terms) ---
        # This is a spin-flip term with matrix element 2 * (J/4) = J/2
        # It only acts on bonds where spins are different.
        is_flippable = (spins != s_rolled)
        offdiag_mels = is_flippable * (self.J / 2.0)

        # Generate all N possible flipped configurations for each sample
        # `flipped_configs[b, j, :]` is `samples[b,:]` with bond j flipped.
        j_indices = jnp.arange(N)
        jp1_indices = (jnp.arange(N) + 1) % N

        # Create a mask to flip spins at j and j+1 for each of the N bonds
        flip_mask = jax.nn.one_hot(j_indices, N) + jax.nn.one_hot(jp1_indices, N) # Shape: (N, N)

        # Tile samples and flip_mask for broadcasting
        samples_tiled = jnp.tile(samples[:, None, :], (1, N, 1)) # Shape: (B, N, N)
        flip_mask_bcast = flip_mask[None, :, :]                   # Shape: (1, N, N)

        # The flipper is -2 * sample_value at the sites to be flipped
        flipper = -2 * samples_tiled * flip_mask_bcast
        offdiag_configs = samples_tiled + flipper

        # --- Combine and Format Output ---
        # Add a dimension to match the shape of the off-diagonal parts
        diag_configs = samples[:, None, :]   # Shape (B, 1, N)
        diag_mels = diag_mels[:, None]       # Shape (B, 1)

        # Concatenate diagonal and off-diagonal parts
        samples_prime = jnp.concatenate([diag_configs, offdiag_configs], axis=1)
        mels = jnp.concatenate([diag_mels, offdiag_mels], axis=1)

        return samples_prime, mels


def create_local_energy_fn(op: DiscreteOperator, log_psi_apply: AnsatzApply) -> Callable:
    """
    Factory function that returns a JIT-compatible local_energy_fn for discrete systems.
    """
    @jax.jit
    def local_energy_fn(params: Any, samples: ndarray) -> ndarray:
        """
        Calculates the local energy using the formula:
        E_loc(s) = sum_{s'} <s|H|s'> * exp(log_psi(s') - log_psi(s))
        """
        # Get connected states and matrix elements
        samples_prime, mels = op.get_conn(samples)

        # Evaluate log_psi for the original samples
        # Need to reshape for broadcasting: (B,) -> (B, 1)
        log_psi_s = log_psi_apply(params, samples)[:, None]

        # To evaluate log_psi on all s', we need to flatten the first two
        # dimensions (batch, n_conn) and then reshape back.
        batch_size, n_conn, n_sites = samples_prime.shape
        samples_prime_flat = samples_prime.reshape(batch_size * n_conn, n_sites)

        log_psi_s_prime_flat = log_psi_apply(params, samples_prime_flat)
        log_psi_s_prime = log_psi_s_prime_flat.reshape(batch_size, n_conn)

        # Calculate the log-ratio and sum up the terms
        log_ratios = log_psi_s_prime - log_psi_s
        E_loc = jnp.sum(mels * jnp.exp(log_ratios), axis=1)

        return E_loc

    return local_energy_fn
