# SPDX-License-Identifier: Apache-2.0
"""Consumer contract for framework-independent DeepGEMM snapshots."""

import hashlib
import json
from pathlib import Path

import pytest

from scripts.ci import deepgemm_snapshot as dg

KEY = "kernel.fp8_deep_gemm." + "a" * 32


def make_snapshot(root: Path, binary: str = "kernel.cubin") -> Path:
    store = root / "v1/2.2.2-build/1.0+custom/ZW-M890P"
    revision = store / "snapshots/v000000000001"
    kernel = revision / "cache" / KEY
    kernel.mkdir(parents=True)
    files = {"kernel.cu": b"src", binary: b"compiled"}
    for name, data in files.items():
        (kernel / name).write_bytes(data)
    manifest = {KEY: {k: hashlib.sha256(v).hexdigest() for k, v in files.items()}}
    (revision / "manifest.json").write_text(json.dumps(manifest))
    (store / "current").symlink_to("snapshots/v000000000001")
    return store


@pytest.mark.parametrize("binary", ["kernel.cubin", "kernel.hgbin"])
def test_shared_snapshot_is_private_after_restore(tmp_path, monkeypatch, binary):
    store = make_snapshot(tmp_path, binary)
    monkeypatch.setattr(dg, "version", lambda name: "1.0+custom")
    monkeypatch.setattr(
        dg.subprocess, "check_output", lambda *a, **kw: "Release version 2.2.2-build\n"
    )
    assert dg.runtime_namespace(tmp_path, "zhenwu_m890") == store
    assert dg.runtime_namespace(tmp_path, "zhenwu_810e") != store
    private = tmp_path / "work"
    assert dg.restore(store, private) == 1
    file = private / "cache" / KEY / binary
    assert file.read_bytes() == b"compiled"
    file.write_bytes(b"private")
    assert (store / "current/cache" / KEY / binary).read_bytes() == b"compiled"
    assert set(private.iterdir()) == {private / "cache"}


@pytest.mark.parametrize("problem", ["content", "symlink", "pointer", "traversal"])
def test_bad_snapshot_never_exposes_partial_cache(tmp_path, problem):
    store = make_snapshot(tmp_path)
    entry = store / "current/cache" / KEY
    if problem == "content":
        (entry / "kernel.cubin").write_bytes(b"corrupt")
    elif problem == "symlink":
        (entry / "kernel.cubin").unlink()
        (entry / "kernel.cubin").symlink_to(entry / "kernel.cu")
    elif problem == "pointer":
        (store / "current").unlink()
        (store / "current").symlink_to("../another")
    else:
        (store / "current/manifest.json").write_text(json.dumps({"../outside": {}}))
    private = tmp_path / "private"
    with pytest.raises(ValueError):
        dg.restore(store, private)
    assert not (private / "cache").exists()


def test_recipe_restore_precedes_platform_import():
    ci = Path(__file__).resolve().parents[2] / "scripts/ci"
    pod = (ci / "ppu_k8s_pod_entrypoint.sh").read_text()
    entry = (ci / "ppu_e2e_recipe_sanity.sh").read_text()
    assert "dg_cache_root=$(mktemp -d /tmp/recipe-deepgemm." in pod
    assert 'DG_JIT_CACHE_DIR="${dg_cache_root}" DG_CACHE_DIR="${dg_cache_root}"' in pod
    assert entry.index("deepgemm_snapshot.py") < entry.index(
        "record_phase platform_check"
    )
