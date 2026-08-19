"""Spawn a skeg server for the duration of the test session."""

from __future__ import annotations

import os
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent.parent
DEFAULT_SKEG = REPO_ROOT / "target" / "release" / "skeg"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _wait_tcp(port: int, timeout: float = 30) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return True
        except OSError:
            time.sleep(0.1)
    return False


@pytest.fixture(scope="session")
def resp_server() -> dict:
    """A live skeg-resp3, the protocol the retriever speaks."""
    skeg = os.environ.get("SKEG_RESP3_BIN")
    if not skeg or not Path(skeg).exists():
        pytest.skip(
            "set SKEG_RESP3_BIN to a skeg-resp3 binary "
            "(cargo build --release --bin skeg-resp3, in a skeg checkout)"
        )
    data_dir = Path(tempfile.mkdtemp(prefix="skeg-ollama-"))
    port = _free_port()
    proc = subprocess.Popen(
        [skeg, "--data-dir", str(data_dir), "--addr", f"127.0.0.1:{port}"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    if not _wait_tcp(port):
        proc.terminate()
        pytest.fail("skeg-server did not start")
    yield {"host": "127.0.0.1", "port": port, "data_dir": data_dir}
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
    import shutil

    shutil.rmtree(data_dir, ignore_errors=True)
