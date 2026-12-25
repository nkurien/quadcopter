"""State estimation interfaces and the Perfect debugging estimator.

Design rule (CLAUDE.md, ch11_simulation.tex):
The controller sees only ``StateEstimate`` and references, never the true
``RigidBodyState``. ``PerfectEstimator`` is a named, deliberate exception
used to isolate controller behavior before adding sensor noise and bias (M3).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from quadpoc.attitude import quat_normalize
from quadpoc.dynamics import RigidBodyState


@dataclass(frozen=True)
class StateEstimate:
    """Estimated 6-DOF vehicle state passed to controllers (all SI)."""

    p: np.ndarray
    v: np.ndarray
    q: np.ndarray
    omega: np.ndarray


class Estimator(Protocol):
    """Common interface shared by Perfect, Complementary, Mahony, and Kalman estimators."""

    def reset(self, initial_state: RigidBodyState | None = None) -> None: ...

    def update(self, meas: object, dt: float) -> StateEstimate: ...


class PerfectEstimator:
    """Deliberate truth pass-through estimator for controller debugging (ch06_estimation.tex)."""

    def __init__(self) -> None:
        self._estimate: StateEstimate | None = None

    def reset(self, initial_state: RigidBodyState | None = None) -> None:
        if initial_state is None:
            self._estimate = None
        else:
            self._estimate = self._from_true_state(initial_state)

    @staticmethod
    def _from_true_state(state: RigidBodyState) -> StateEstimate:
        return StateEstimate(
            p=state.p.copy(),
            v=state.v.copy(),
            q=quat_normalize(state.q.copy()),
            omega=state.omega.copy(),
        )

    def update(self, meas: RigidBodyState, dt: float) -> StateEstimate:
        """Return an exact copy of the true state as a StateEstimate."""
        _ = dt
        self._estimate = self._from_true_state(meas)
        return self._estimate
