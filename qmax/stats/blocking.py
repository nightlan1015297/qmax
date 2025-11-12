import jax.numpy as jnp
from jax.numpy import ndarray
from typing import Tuple

def blocking_analysis(data: ndarray) -> Tuple[ndarray, ndarray]:
    """
    Performs a blocking analysis to estimate the standard error of the mean for a
    correlated time series.

    The function computes the mean and standard error for different block sizes.
    As the block size increases, the correlations between block averages decrease,
    and the estimated standard error should plateau to its true value.

    Args:
        data: A 1D array of observables (e.g., a time series of energies).
              The length of the data should ideally be a power of 2.

    Returns:
        A tuple of (block_sizes, errors):
        - block_sizes: An array of the block sizes used.
        - errors: An array of the corresponding estimated standard errors of the mean.
    """
    n_total = data.shape[0]

    # Determine block sizes to test, e.g., powers of 2
    # We stop when we have fewer than 16 blocks to ensure statistical reliability.
    max_power = int(jnp.log2(n_total / 16)) if n_total >= 16 else 0
    if max_power <= 0:
        raise ValueError("Data series is too short for blocking analysis. Need at least 16 data points.")

    block_powers = jnp.arange(0, max_power)
    block_sizes_to_test = 2**block_powers

    errors = []
    for B in block_sizes_to_test:
        n_blocks = n_total // B

        # Reshape data into blocks and calculate the mean of each block
        blocked_data = data[:n_blocks * B].reshape(n_blocks, B)
        block_means = jnp.mean(blocked_data, axis=1)

        # The standard error of the mean is the standard deviation of the
        # block means divided by the square root of the number of blocks (minus 1).
        # Variance of the block means, ddof=1 for an unbiased estimator.
        var_of_means = jnp.var(block_means, ddof=1)
        error = jnp.sqrt(var_of_means / n_blocks)
        errors.append(error)

    return block_sizes_to_test, jnp.array(errors)
