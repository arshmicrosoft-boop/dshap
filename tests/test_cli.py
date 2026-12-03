"""CLI smoke tests: the command line must reach the same execution path."""

from __future__ import annotations

from dshap.cli import main
from dshap.manifest import load_manifest, verify_manifest
from dshap.results import read_values


def test_value_exact_then_manifest_verify(make_csv, tmp_path, capsys):
    csv_path = make_csv(n=12)
    values_path = tmp_path / "values.json"
    manifest_path = tmp_path / "manifest.json"
    code = main(
        [
            "--home",
            str(tmp_path / "state"),
            "value",
            "exact",
            "--data",
            str(csv_path),
            "--label-column",
            "label",
            "--model",
            "centroid",
            "--validation-fraction",
            "0.25",
            "--output",
            str(values_path),
            "--manifest",
            str(manifest_path),
        ]
    )
    assert code == 0
    assert read_values(values_path).n == 9
    assert verify_manifest(load_manifest(manifest_path)).n_rows == 9
    assert "merkle root" in capsys.readouterr().out

    verify_code = main(["manifest", "verify", "--manifest", str(manifest_path)])
    assert verify_code == 0
    assert "OK: 9 rows" in capsys.readouterr().out


def test_manifest_build_from_values(make_csv, tmp_path):
    csv_path = make_csv(n=12)
    values_path = tmp_path / "values.json"
    first_manifest = tmp_path / "first.json"
    second_manifest = tmp_path / "second.json"
    assert (
        main(
            [
                "--home",
                str(tmp_path / "state"),
                "value",
                "exact",
                "--data",
                str(csv_path),
                "--label-column",
                "label",
                "--validation-fraction",
                "0.25",
                "--output",
                str(values_path),
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "manifest",
                "build",
                "--values",
                str(values_path),
                "--out",
                str(first_manifest),
                "--policy",
                "clamp",
            ]
        )
        == 0
    )
    assert (
        main(
            [
                "manifest",
                "build",
                "--values",
                str(values_path),
                "--out",
                str(second_manifest),
                "--policy",
                "clamp",
            ]
        )
        == 0
    )
    assert first_manifest.read_bytes() == second_manifest.read_bytes()


def test_cache_stats_and_demo(tmp_path, capsys):
    assert main(["--home", str(tmp_path / "state"), "cache", "stats"]) == 0
    assert "entries" in capsys.readouterr().out
    assert main(["demo", "--n", "5", "--permutations", "200", "--seed", "1"]) == 0
    assert "max |error|" in capsys.readouterr().out


def test_invalid_input_returns_a_nonzero_code(tmp_path, capsys):
    code = main(
        [
            "value",
            "exact",
            "--data",
            str(tmp_path / "missing.csv"),
            "--label-column",
            "label",
        ]
    )
    assert code == 1
    assert "error:" in capsys.readouterr().err
