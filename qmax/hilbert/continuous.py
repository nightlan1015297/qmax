from flax.struct import dataclass
import jax.numpy as jnp
from qmax.hilbert.abstract import AbstractHilbert
from typing import Tuple

@dataclass
class Particle(AbstractHilbert):
    """Hilbert space for a system of particles in continuous space."""
    N: int
    dim: int = 3
    pbc: bool = False

    @property
    def size(self) -> int:
        return self.N * self.dim

    @property
    def shape(self) -> Tuple[int, ...]:
        return (self.N, self.dim)
