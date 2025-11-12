import flax.linen as nn
import jax.numpy as jnp
from qmax.hilbert.abstract import AbstractHilbert

class RBM(nn.Module):
    """Restricted Boltzmann Machine for discrete variables."""
    hilbert: AbstractHilbert
    alpha: int = 1  # Ratio of hidden to visible units

    @nn.compact
    def __call__(self, x):
        """
        Calculates the log-amplitude of the RBM wavefunction.

        Args:
            x: samples of shape (batch_size, *hilbert.shape)

        Returns:
            log_psi of shape (batch_size,)
        """
        N = self.hilbert.size
        M = int(self.alpha * N)

        W = self.param('W', nn.initializers.normal(stddev=0.01), (N, M))
        a = self.param('a', nn.initializers.zeros, (N,))
        b = self.param('b', nn.initializers.zeros, (M,))

        x_reshaped = x.reshape(-1, N)

        v_bias = jnp.dot(x_reshaped, a)
        h_bias_arg = jnp.dot(x_reshaped, W) + b
        h_bias = jnp.sum(nn.softplus(h_bias_arg), axis=-1)

        return v_bias + h_bias

class Jastrow(nn.Module):
    """Two-body Jastrow factor for discrete variables."""
    hilbert: AbstractHilbert

    @nn.compact
    def __call__(self, x):
        """
        Calculates the log-amplitude of the Jastrow wavefunction.
        Assumes a discrete Hilbert space.

        Args:
            x: samples of shape (batch_size, N_sites)

        Returns:
            log_psi of shape (batch_size,)
        """
        if len(self.hilbert.shape) > 1:
            raise NotImplementedError("Jastrow factor is only implemented for discrete systems.")

        N = self.hilbert.size
        x_reshaped = x.reshape(-1, N)

        # Use upper triangle to define unique pairwise interactions
        J_mat = self.param('J', nn.initializers.normal(stddev=0.01), (N, N))
        J_mat = jnp.triu(J_mat, k=1)

        log_psi = jnp.einsum('bi,ij,bj->b', x_reshaped, J_mat, x_reshaped)
        return log_psi

class FermiNet(nn.Module):
    """Placeholder for the FermiNet architecture."""
    hilbert: AbstractHilbert

    def __call__(self, x):
        raise NotImplementedError("FermiNet is a complex model and is not implemented yet.")

class Gaussian(nn.Module):
    """Simple Gaussian ansatz for continuous systems."""
    hilbert: AbstractHilbert

    @nn.compact
    def __call__(self, x):
        """
        Calculates log-amplitude for a simple Gaussian: exp(-alpha * |x|^2).

        Args:
            x: samples of shape (batch_size, N, dim)

        Returns:
            log_psi of shape (batch_size,)
        """
        alpha = self.param('alpha', nn.initializers.ones, (1,))
        # Sum over particle and dimension axes
        log_psi = -alpha[0] * jnp.sum(x**2, axis=tuple(range(1, x.ndim)))
        return log_psi
