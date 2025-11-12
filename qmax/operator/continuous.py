import jax
import jax.numpy as jnp
from jax import vmap
from jax.numpy import ndarray
from typing import Callable, Any

def kinetic_laplacian(log_psi_apply: Callable, params: Any, samples: ndarray) -> ndarray:
    """
    Helper for continuous systems to compute the kinetic energy term.
    This function computes -0.5 * (nabla^2 psi / psi) using the log-wavefunction.
    The formula used is: E_kin = -0.5 * (nabla^2 log_psi + (nabla log_psi)^2)

    Args:
        log_psi_apply: The ansatz.apply_fn.
        params: The entire params PyTree.
        samples: Input samples of shape (batch_size, N, dim).

    Returns:
        The kinetic energy for each sample, shape (batch_size,).
    """

    # A function that evaluates the log-wavefunction for a single configuration
    def single_sample_log_psi(p, s_one):
        # log_psi_apply expects a batch, so we add and remove the batch dimension
        log_psi = log_psi_apply(p, s_one[jnp.newaxis, ...])
        return log_psi.squeeze()

    def ke_fn_single(single_sample):
        # Get the shape for reshaping the Hessian
        N, dim = single_sample.shape

        # Function to compute gradient and hessian for one sample
        grad_fn = jax.grad(single_sample_log_psi, argnums=1)
        hess_fn = jax.hessian(single_sample_log_psi, argnums=1)

        # Calculate gradient term: (nabla log_psi)^2
        grad_val = grad_fn(params, single_sample)  # Shape (N, dim)
        grad_sq = jnp.sum(grad_val**2)

        # Calculate laplacian term: nabla^2 log_psi = tr(Hessian)
        hess_val = hess_fn(params, single_sample)  # Shape (N, dim, N, dim)
        hess_reshaped = hess_val.reshape(N * dim, N * dim)
        laplacian = jnp.trace(hess_reshaped)

        return -0.5 * (laplacian + grad_sq)

    # Vmap the single-sample kinetic energy function over the entire batch
    return vmap(ke_fn_single)(samples)

def potential_coulomb(samples: ndarray, atoms: ndarray, charges: ndarray) -> ndarray:
    """
    Helper for computing the Coulomb potential energy from fixed atoms.
    Calculates V = sum_{i,A} -Z_A / |r_i - R_A|.
    Does not include electron-electron or atom-atom repulsion.

    Args:
        samples: Electron positions, shape (batch_size, N_electrons, dim).
        atoms: Atomic positions, shape (n_atoms, dim).
        charges: Atomic charges, shape (n_atoms,).

    Returns:
        The potential energy for each sample, shape (batch_size,).
    """
    # Expand dims for broadcasting:
    # samples -> (batch, N, 1, dim)
    # atoms   -> (1,     1, A, dim)
    samples_exp = samples[:, :, jnp.newaxis, :]
    atoms_exp = atoms[jnp.newaxis, jnp.newaxis, :, :]

    # Pairwise differences
    diff = samples_exp - atoms_exp  # Shape (batch, N, A, dim)
    dist = jnp.linalg.norm(diff, axis=-1)

    # Coulomb potential V = -Z / r
    # charges -> (1, 1, A)
    charges_exp = charges[jnp.newaxis, jnp.newaxis, :]

    # Add a small epsilon to avoid division by zero if an electron is on top of an atom
    potential = -charges_exp / (dist + 1e-9) # Shape (batch, N, A)

    # Sum over all electrons and atoms for each element in the batch
    total_potential = jnp.sum(potential, axis=(1, 2)) # Shape (batch,)
    return total_potential
