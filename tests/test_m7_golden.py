"""Tests for Milestone M7 golden-trace export and Rust/C++ config synchronization."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from quadpoc.golden import (
    DEFAULT_GOLDEN_DIR,
    export_all_golden_traces,
    render_cpp_params_source,
    render_rust_params_source,
)
from quadpoc.params import Params


def _read_csv_numeric(path: Path) -> tuple[list[str], np.ndarray]:
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows = [[float(cell) for cell in row] for row in reader if row]
    return header, np.asarray(rows, dtype=np.float64)


class TestGoldenExportAndSync:
    """Shared M7 golden-trace generation and vehicle.yaml -> Rust/C++ params parity."""

    def test_rust_params_file_matches_vehicle_yaml(self, params: Params) -> None:
        # Arrange
        rust_params = Path(__file__).resolve().parents[1] / "ports" / "rust" / "src" / "params.rs"

        # Act
        expected = render_rust_params_source(params)
        actual = rust_params.read_text(encoding="utf-8")

        # Assert
        assert actual == expected

    def test_cpp_params_header_matches_vehicle_yaml(self, params: Params) -> None:
        # Arrange
        cpp_params = (
            Path(__file__).resolve().parents[1]
            / "ports"
            / "cpp"
            / "include"
            / "quadpoc"
            / "params.hpp"
        )

        # Act
        expected = render_cpp_params_source(params)
        actual = cpp_params.read_text(encoding="utf-8")

        # Assert
        assert actual == expected

    def test_committed_golden_traces_match_fresh_export(
        self,
        params: Params,
        tmp_path: Path,
    ) -> None:
        # Arrange / Act
        traces = export_all_golden_traces(params, out_dir=tmp_path)

        # Assert
        expected_keys = {
            "s2_roll_step",
            "s3_position_step",
            "s4_lateral_gust",
            "s5_mahony_hover",
            "s6_saturated_step",
        }
        assert set(traces.keys()) == expected_keys
        for name, fresh_path in traces.items():
            committed_path = DEFAULT_GOLDEN_DIR / fresh_path.name
            assert committed_path.exists(), f"Missing committed golden trace: {committed_path}"

            fresh_header, fresh_data = _read_csv_numeric(fresh_path)
            committed_header, committed_data = _read_csv_numeric(committed_path)

            assert fresh_header == committed_header, f"{name}: CSV header mismatch"
            assert fresh_data.shape == committed_data.shape, f"{name}: CSV shape mismatch"
            assert fresh_data.shape[0] > 100
            np.testing.assert_allclose(
                fresh_data,
                committed_data,
                rtol=1e-7,
                atol=1e-9,
                err_msg=f"{name}: committed golden trace is stale",
            )
