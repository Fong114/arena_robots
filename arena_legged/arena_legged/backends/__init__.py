"""PolicyBackend protocol, backend registry, and factory dispatch."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Protocol, runtime_checkable

from arena_legged.contract import PolicyContract
from arena_legged.state import LeggedState


@runtime_checkable
class PolicyBackend(Protocol):
    """Robot- and policy-agnostic execution contract for arena_legged."""

    def reset(self) -> None: ...

    def step(self, state: LeggedState) -> dict[str, float]: ...


BackendFactory = Callable[[PolicyContract, Path], PolicyBackend]
BACKEND_REGISTRY: dict[str, BackendFactory] = {}


def register_backend(name: str, factory: BackendFactory) -> None:
    """Register a PolicyBackend factory by name."""
    BACKEND_REGISTRY[name] = factory


def create_backend(contract: PolicyContract, weights_path: Path) -> PolicyBackend:
    """Instantiate the registered PolicyBackend declared by contract.backend."""
    factory = BACKEND_REGISTRY.get(contract.backend)
    if factory is None:
        registered = ", ".join(sorted(BACKEND_REGISTRY))
        raise KeyError(f"Unknown policy backend {contract.backend!r}, registered: {registered}")
    return factory(contract, weights_path)


def _unitree_rl_gym(contract: PolicyContract, weights_path: Path) -> PolicyBackend:
    from arena_legged.backends.unitree_rl_gym import UnitreeRlGymBackend

    return UnitreeRlGymBackend(contract, weights_path)


def _unitree_rl_lab(contract: PolicyContract, weights_path: Path) -> PolicyBackend:
    from arena_legged.backends.unitree_rl_lab import UnitreeRlLabBackend

    return UnitreeRlLabBackend(contract, weights_path)


register_backend("unitree_rl_gym", _unitree_rl_gym)
register_backend("unitree_rl_lab", _unitree_rl_lab)

__all__ = [
    "BACKEND_REGISTRY",
    "BackendFactory",
    "PolicyBackend",
    "create_backend",
    "register_backend",
]
