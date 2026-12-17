"""Rust core parity: the frozen Python-truth vectors (tests/vectors) must be reproduced within 1e-9.

Skipped unless the binary exists: build it with `cargo build --release` in rust/ and set MOMENT_RS to target/release/moment-rs.
"""
import os
import subprocess
from pathlib import Path

import pytest

V = Path(__file__).resolve().parent / "vectors"
RS = os.environ.get("MOMENT_RS", "")


def run(*args, out=None):
    r = subprocess.run([RS, *args], capture_output=True, text=True)
    if out:
        Path(out).write_text(r.stdout)
    return r


@pytest.mark.skipif(not RS or not Path(RS).exists(), reason="set MOMENT_RS to the built moment-rs binary")
def test_rust_matches_python(tmp_path):
    run("topology", V / "topology_nodes.txt", V / "topology_edges_all.tsv", V / "topology_edges_phys.tsv", out=tmp_path / "t.tsv")
    r = run("compare", tmp_path / "t.tsv", V / "topology_expected.tsv", "1")
    assert r.returncode == 0, r.stdout
    run("lookup", V / "lookup_table.tsv", V / "lookup_queries.tsv", out=tmp_path / "l.tsv")
    r = run("compare", tmp_path / "l.tsv", V / "lookup_expected.tsv", "2")
    assert r.returncode == 0, r.stdout
    bad = (V / "topology_expected.tsv").read_text().replace("1.791759469228055", "1.79")
    (tmp_path / "bad.tsv").write_text(bad)
    assert run("compare", tmp_path / "t.tsv", tmp_path / "bad.tsv", "1").returncode == 1   # a wrong value must be caught
