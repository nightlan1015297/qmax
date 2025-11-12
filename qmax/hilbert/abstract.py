from flax.struct import dataclass
import jax.numpy as jnp
from typing import Any, Tuple

@dataclass
class AbstractHilbert:
    """Abstract base class for Hilbert spaces."""

    @property
    def size(self) -> int:
        """Total number of degrees of freedom in the Hilbert space."""
        raise NotImplementedError

    @property
    def shape(self) -> Tuple[int, ...]:
        """The shape of a single sample."""
        raise NotImplementedError

    @property
    def dtype(self) -> Any:
        """The data type of a single sample."""
        return jnp.float32 # Default dtype
