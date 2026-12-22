# SPDX-License-Identifier: Apache-2.0
"""Read and publish framework-independent DeepGEMM snapshots."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.ci import deepgemm_snapshot as dg
from scripts.ci import publish_deepgemm_snapshot as writer
from scripts.ci import restore_deepgemm_snapshot as recipe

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
    monkeypatch.setattr(recipe, "version", lambda name: "1.0+custom")
    monkeypatch.setattr(
        recipe.subprocess,
        "check_output",
        lambda *a, **kw: "Release version 2.2.2-build\n",
    )
    assert recipe.runtime_namespace(tmp_path, "zhenwu_m890") == store
    assert recipe.runtime_namespace(tmp_path, "zhenwu_810e") != store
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


def warmup(tmp_path, index):
    source = tmp_path / str(index)
    kernel = source / "cache" / f"kernel.fp8_deep_gemm.{index:032x}"
    kernel.mkdir(parents=True)
    (kernel / "kernel.cu").write_text(f"source-{index}")
    (kernel / "kernel.cubin").write_text(f"binary-{index}")
    return source


def test_extend_foreign_snapshot_and_roll_back(tmp_path):
    # The existing fixture models a snapshot published outside this repository.
    store = make_snapshot(tmp_path)
    original = store / "snapshots/v000000000001/cache" / KEY / "kernel.cubin"
    second = writer.publish(store, warmup(tmp_path, 2))
    current = store / "current/cache" / KEY / "kernel.cubin"
    assert os.path.samefile(original, current)
    assert dg.restore(store, tmp_path / "second") == 2
    assert writer.rollback(store, "v000000000001") == "v000000000001"
    assert dg.restore(store, tmp_path / "first") == 1
    writer.rollback(store, second)
    for index in (3, 4, 5):
        writer.publish(store, warmup(tmp_path, index))
    assert writer.revisions(store / "snapshots") == [
        "v000000000003",
        "v000000000004",
        "v000000000005",
    ]
    assert dg.restore(store, tmp_path / "final") == 5
    assert current.read_bytes() == b"compiled"
    with pytest.raises(FileNotFoundError):
        writer.rollback(store, second)
    assert dg.current(store) == "v000000000005"


def test_conflict_or_untrusted_input_cannot_replace_current(tmp_path):
    store = make_snapshot(tmp_path)
    before = dg.current(store)
    conflict = warmup(tmp_path, 1)
    kernel = next((conflict / "cache").iterdir())
    kernel = kernel.rename(kernel.with_name(KEY))
    with pytest.raises(ValueError, match="conflicting kernel"):
        writer.publish(store, conflict)
    (kernel / "kernel.cubin").unlink()
    (kernel / "kernel.cubin").symlink_to(kernel / "kernel.cu")
    with pytest.raises(ValueError):
        writer.publish(store, conflict)
    with (
        writer.writer(store),
        pytest.raises(TimeoutError),
        writer.writer(store, timeout=0),
    ):
        pytest.fail("a second publisher acquired the namespace lock")
    assert dg.current(store) == before
    assert dg.restore(store, tmp_path / "unchanged") == 1


def test_offline_cli_merges_concurrent_publishers(tmp_path):
    cli = [
        sys.executable,
        "-IB",
        writer.__file__,
        "--root",
        str(tmp_path),
        "--sdk",
        "sdk",
        "--version",
        "lib+1",
        "--board",
        "ZW-M890P",
    ]
    first, second = warmup(tmp_path, 1), warmup(tmp_path, 2)
    with subprocess.Popen([*cli, "--publish", first]) as proc:
        subprocess.run([*cli, "--publish", second], check=True)
        assert proc.wait(timeout=15) == 0
    store = dg.namespace(tmp_path, "sdk", "lib+1", "ZW-M890P")
    assert dg.restore(store, tmp_path / "full") == 2
    subprocess.run([*cli, "--rollback", "v000000000001"], check=True)
    assert dg.restore(store, tmp_path / "rolled-back") == 1


def test_recipe_restore_precedes_platform_import():
    ci = Path(__file__).resolve().parents[2] / "scripts/ci"
    pod = (ci / "ppu_k8s_pod_entrypoint.sh").read_text()
    entry = (ci / "ppu_e2e_recipe_sanity.sh").read_text()
    assert "dg_cache_root=$(mktemp -d /tmp/recipe-deepgemm." in pod
    assert 'DG_JIT_CACHE_DIR="${dg_cache_root}" DG_CACHE_DIR="${dg_cache_root}"' in pod
    assert entry.index("restore_deepgemm_snapshot.py") < entry.index(
        "record_phase platform_check"
    )
