"""Tests for Milestone M7 golden-trace export and Rust config synchronization."""

from __future__ import annotations

from pathlib import Path

from quadpoc.golden import (
    export_all_golden_traces,
    render_cpp_params_source,
    render_rust_params_source,
)
from quadpoc.params import Params


class TestGoldenExportAndSync:
    """Shared M7 golden-trace generation and vehicle.yaml -> Rust params parity."""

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

    def test_export_all_golden_traces_writes_nonempty_csvs(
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
        for path in traces.values():
            lines = path.read_text(encoding="utf-8").splitlines()
            assert len(lines) > 100
