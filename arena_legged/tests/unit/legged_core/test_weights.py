"""Verified weights resolution into cache_root and mismatch rejection."""

from __future__ import annotations

import functools
import hashlib
import http.server
import threading
from pathlib import Path

import pytest
import yaml

from arena_legged.weights import ChecksumError, package_dir, read, resolve_weights


@pytest.mark.network
def test_resolve_weights_verifies_real_manifest_and_rejects_unknown_key() -> None:
    entries = {entry.dest: entry for entry in read(package_dir())}
    assert "model/g1/motion.pt" in entries
    assert "model/g1/unitree_rl_lab_v0.onnx" in entries

    gym_path = resolve_weights("model/g1/motion.pt")
    lab_path = resolve_weights("model/g1/unitree_rl_lab_v0.onnx")
    assert gym_path.is_file()
    assert lab_path.is_file()

    with pytest.raises(KeyError):
        resolve_weights("model/g1/missing.onnx")


def test_resolve_weights_fetches_into_cache_and_rejects_tampered_bytes(tmp_path: Path) -> None:
    serve_dir = tmp_path / "srv"
    serve_dir.mkdir()
    payload = b"arena-legged-real-checkpoint-bytes"
    (serve_dir / "ckpt.onnx").write_bytes(payload)
    good_sha = hashlib.sha256(payload).hexdigest()
    bad_sha = "0" * 64

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_dir))
    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        url = f"http://127.0.0.1:{port}/ckpt.onnx"

        good_dir = tmp_path / "good_pkg"
        good_dir.mkdir()
        (good_dir / "weights.yaml").write_text(yaml.safe_dump({"files": [{"url": url, "dest": "model/test/ckpt.onnx", "sha256": good_sha}]}))
        good_cache = tmp_path / "good_cache"
        resolved = resolve_weights("model/test/ckpt.onnx", manifest_dir=good_dir, cache=good_cache)
        assert resolved.is_file()
        assert resolved.resolve().is_relative_to(good_cache.resolve())
        assert resolved.read_bytes() == payload

        resolved.write_bytes(b"corrupted")
        with pytest.raises(ChecksumError):
            resolve_weights("model/test/ckpt.onnx", manifest_dir=good_dir, cache=good_cache)

        bad_dir = tmp_path / "bad_pkg"
        bad_dir.mkdir()
        (bad_dir / "weights.yaml").write_text(yaml.safe_dump({"files": [{"url": url, "dest": "model/test/ckpt.onnx", "sha256": bad_sha}]}))
        with pytest.raises(ChecksumError):
            resolve_weights("model/test/ckpt.onnx", manifest_dir=bad_dir, cache=tmp_path / "bad_cache")
    finally:
        server.shutdown()
        server.server_close()


def test_resolve_weights_fetches_only_its_entry_and_leaves_the_manifest_dir_alone(tmp_path: Path) -> None:
    serve_dir = tmp_path / "srv"
    serve_dir.mkdir()
    payload = b"arena-legged-real-checkpoint-bytes"
    (serve_dir / "ckpt.onnx").write_bytes(payload)
    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_dir))
    server = http.server.HTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        port = server.server_address[1]
        manifest_dir = tmp_path / "pkg"
        manifest_dir.mkdir()
        files = [
            {"url": f"http://127.0.0.1:{port}/missing.onnx", "dest": "model/other/missing.onnx", "sha256": "1" * 64},
            {"url": f"http://127.0.0.1:{port}/ckpt.onnx", "dest": "model/test/ckpt.onnx", "sha256": hashlib.sha256(payload).hexdigest()},
        ]
        (manifest_dir / "weights.yaml").write_text(yaml.safe_dump({"files": files}))
        resolved = resolve_weights("model/test/ckpt.onnx", manifest_dir=manifest_dir, cache=tmp_path / "cache")
        assert resolved.read_bytes() == payload
        assert sorted(path.name for path in manifest_dir.rglob("*")) == ["weights.yaml"]
    finally:
        server.shutdown()
        server.server_close()
