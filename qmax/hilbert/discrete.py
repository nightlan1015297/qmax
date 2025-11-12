from flax.struct import dataclass
import jax.numpy as jnp
from qmax.hilbert.abstract import AbstractHilbert
from typing import Tuple, Any

@dataclass
class Spin(AbstractHilbert):
    """Hilbert space for a chain of spins."""
    N: int
    S: float = 0.5

    @property
    def size(self) -> int:
        return self.N

    @property
    def shape(self) -> Tuple[int, ...]:
        return (self.N,)

@dataclass
class Fermion(AbstractHilbert):
    """Hilbert space for a system of fermions."""
    N_sites: int
    N_up: int
    N_down: int

    @property
    def size(self) -> int:
        return self.N_sites

    @property
    def shape(self) -> Tuple[int, ...]:
        return (self.N_sites,)

    @property
    def dtype(self) -> Any:
        return jnp.int32

@dataclass
class Boson(AbstractHilbert):
    """Hilbert space for a system of bosons."""
    N_sites: int
    N_max: int

    @property
    def size(self) -> int:
        return self.N_sites

    @property
    def shape(self) -> Tuple[int, ...]:
        return (self.N_sites,)

    @property
    def dtype(self) -> Any:
        return jnp.int32
