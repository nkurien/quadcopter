"""Shared pytest fixtures for quadpoc test suites."""

from __future__ import annotations

import pytest

from quadpoc.params import Params, VehicleParams, load_params


@pytest.fixture(scope="session")
def params() -> Params:
    """Reference vehicle, gain, rate, sensor, and M0 benchmark parameters."""
    return load_params()


@pytest.fixture(scope="session")
def vehicle(params: Params) -> VehicleParams:
    """Reference vehicle parameters (tab:vehicle)."""
    return params.vehicle
