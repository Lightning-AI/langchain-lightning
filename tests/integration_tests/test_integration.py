"""Live Lightning sandbox integration tests.

Requires ``LIGHTNING_API_KEY`` (or ``LIGHTNING_SANDBOX_API_KEY``). Run with:

    make integration_tests
"""

from __future__ import annotations

import base64
import shlex
import uuid
from typing import TYPE_CHECKING

import pytest
from langchain_tests.integration_tests import SandboxIntegrationTests

from langchain_lightning import (
    DEFAULT_WORKDIR,
    LightningSandbox,
    ensure_workdir,
    resume_if_needed,
)
from langchain_lightning.sandbox import TIMEOUT_EXIT_CODE
from tests.integration_tests.helpers import (
    DEFAULT_RUNTIME,
    create_test_sandbox,
    require_api_key,
    safe_delete,
    safe_delete_id,
    sandbox_client,
    wait_for_snapshot_ready,
    wait_until_command,
    wait_until_status,
)

_NONZERO_EXIT = 42

if TYPE_CHECKING:
    from collections.abc import Iterator

    from deepagents.backends.protocol import SandboxBackendProtocol

# Individual live operations can take tens of seconds (create / stop / resume).
pytestmark = pytest.mark.timeout(600)


@pytest.fixture(scope="module")
def shared_backend() -> Iterator[LightningSandbox]:
    """One python313 sandbox shared by shell/file tests in this module."""
    require_api_key()
    instance = create_test_sandbox(
        persistent=False,
        name=f"langchain-lightning-shared-{uuid.uuid4().hex[:8]}",
    )
    ensure_workdir(instance, "/workspace")
    backend = LightningSandbox(sandbox=instance, workdir="/workspace")
    try:
        yield backend
    finally:
        safe_delete(instance)


class TestLightningSandboxStandard(SandboxIntegrationTests):
    """Deep Agents standard sandbox protocol suite against a live Lightning box."""

    @pytest.fixture(scope="class")
    def sandbox(self) -> Iterator[SandboxBackendProtocol]:
        require_api_key()
        instance = create_test_sandbox(
            persistent=False,
            name=f"langchain-lightning-standard-{uuid.uuid4().hex[:8]}",
        )
        ensure_workdir(instance, DEFAULT_WORKDIR)
        backend = LightningSandbox(sandbox=instance, workdir=DEFAULT_WORKDIR)
        try:
            yield backend
        finally:
            safe_delete(instance)


class TestLightningCreateAndRuntime:
    """Creation and runtime verification."""

    def test_create_defaults_to_python313_runtime(
        self, shared_backend: LightningSandbox
    ) -> None:
        instance = shared_backend.sandbox
        assert (instance.status or "").lower() in {"running", "ready"}
        assert instance.runtime in {DEFAULT_RUNTIME, "python313"}
        assert shared_backend.id == instance.sandbox_id

        result = shared_backend.execute(
            "python3 --version && which python3",
            timeout=60,
        )
        assert result.exit_code == 0, result.output
        assert "Python 3" in result.output
        assert "python" in result.output.lower()

    def test_sandbox_id_round_trips_through_backend(
        self, shared_backend: LightningSandbox
    ) -> None:
        assert shared_backend.id
        assert shared_backend.sandbox.sandbox_id == shared_backend.id
        assert shared_backend.get_work_dir() == "/workspace"


class TestLightningShellAndFiles:
    """Shell execution and file transfer against a live sandbox."""

    def test_execute_shell_commands(self, shared_backend: LightningSandbox) -> None:
        result = shared_backend.execute(
            "set -e; pwd; echo hello-from-shell; uname -s",
            timeout=60,
        )
        assert result.exit_code == 0, result.output
        assert "/workspace" in result.output
        assert "hello-from-shell" in result.output
        assert "Linux" in result.output

    def test_execute_nonzero_exit(self, shared_backend: LightningSandbox) -> None:
        result = shared_backend.execute(f"bash -c 'exit {_NONZERO_EXIT}'", timeout=30)
        assert result.exit_code == _NONZERO_EXIT

    def test_execute_timeout(self, shared_backend: LightningSandbox) -> None:
        result = shared_backend.execute("sleep 30", timeout=2)
        assert result.exit_code == TIMEOUT_EXIT_CODE

    def test_workdir_is_created_and_writable(
        self, shared_backend: LightningSandbox
    ) -> None:
        workdir = f"/workspace/lc-{uuid.uuid4().hex[:8]}"
        ensure_workdir(shared_backend.sandbox, workdir)
        backend = LightningSandbox(sandbox=shared_backend.sandbox, workdir=workdir)

        result = backend.execute(
            "pwd && echo writable > marker.txt && cat marker.txt",
            timeout=60,
        )
        assert result.exit_code == 0, result.output
        assert workdir in result.output
        assert "writable" in result.output

    def test_write_read_via_backend_api(self, shared_backend: LightningSandbox) -> None:
        path = f"/workspace/note-{uuid.uuid4().hex[:8]}.txt"
        content = "line-one\nline-two\n"

        write = shared_backend.write(path, content)
        assert write.error is None, write
        assert write.path == path

        read = shared_backend.read(path)
        assert read.error is None, read
        assert read.file_data is not None
        assert "line-one" in read.file_data["content"]
        assert "line-two" in read.file_data["content"]

        cat = shared_backend.execute(f"cat {path}", timeout=30)
        assert cat.exit_code == 0
        assert cat.output == content

    def test_binary_upload_download_roundtrip(
        self, shared_backend: LightningSandbox
    ) -> None:
        path = f"/workspace/bin-{uuid.uuid4().hex[:8]}.dat"
        payload = bytes(range(256)) + b"\x00\xff\x01hello"

        upload = shared_backend.upload_files([(path, payload)])
        assert len(upload) == 1
        assert upload[0].error is None, upload[0]

        download = shared_backend.download_files([path])
        assert len(download) == 1
        assert download[0].error is None, download[0]
        assert download[0].content == payload

        shell = shared_backend.execute(
            f"base64 -w0 {path} 2>/dev/null || base64 {path}",
            timeout=60,
        )
        assert shell.exit_code == 0, shell.output
        decoded = base64.b64decode("".join(shell.output.split()))
        assert decoded == payload

    def test_ls_and_glob(self, shared_backend: LightningSandbox) -> None:
        sub = f"/workspace/tree-{uuid.uuid4().hex[:8]}"
        setup = shared_backend.execute(
            f"mkdir -p {sub} && echo x > {sub}/a.py && echo y > {sub}/b.txt",
            timeout=60,
        )
        assert setup.exit_code == 0, setup.output

        listing = shared_backend.ls(sub)
        listing_text = str(listing)
        assert "a.py" in listing_text
        assert "b.txt" in listing_text

        found = shared_backend.glob("*.py", path=sub)
        found_text = str(found)
        assert "a.py" in found_text


class TestLightningPauseResume:
    """Persistent sandbox stop/resume lifecycle."""

    def test_stop_and_resume_preserves_files(self) -> None:
        require_api_key()
        client = sandbox_client()
        instance = create_test_sandbox(
            persistent=True,
            name=f"langchain-lightning-resume-{uuid.uuid4().hex[:8]}",
        )
        sandbox_id = instance.sandbox_id
        try:
            ensure_workdir(instance, "/workspace")
            backend = LightningSandbox(sandbox=instance, workdir="/workspace")
            marker_path = f"/workspace/persist-{uuid.uuid4().hex[:8]}.txt"
            marker = f"persist-{uuid.uuid4().hex}"

            written = backend.write(marker_path, marker + "\n")
            assert written.error is None, written
            check = backend.execute(f"cat {marker_path}", timeout=30)
            assert check.exit_code == 0
            assert marker in check.output
            assert instance.persistent is True

            auto_snapshot = instance.stop()
            assert isinstance(auto_snapshot, str)
            wait_for_snapshot_ready(client, auto_snapshot)

            status = wait_until_status(
                client,
                sandbox_id,
                wanted={"paused", "stopped", "idle"},
            )
            assert status in {"paused", "stopped", "idle"}

            # Post-resume the agent is often unreachable for a few seconds; keep
            # re-fetching until cat succeeds twice on the same backend handle.
            _backend2, after = wait_until_command(
                sandbox_id,
                f"cat {shlex.quote(marker_path)}",
                workdir="/workspace",
                contains=marker,
                timeout_s=300,
            )
            assert after.exit_code == 0, after.output
            assert marker in after.output
        finally:
            safe_delete_id(sandbox_id)
            safe_delete(instance)


class TestLightningReconnect:
    """Get-by-id reconnect path used by host agents."""

    def test_get_existing_running_sandbox(
        self, shared_backend: LightningSandbox
    ) -> None:
        client = sandbox_client()
        fetched = client.get(shared_backend.id)
        assert fetched.sandbox_id == shared_backend.id
        assert (fetched.status or "").lower() in {"running", "ready"}

        backend = LightningSandbox(
            sandbox=resume_if_needed(fetched),
            workdir="/workspace",
        )
        result = backend.execute("echo reconnect-ok", timeout=30)
        assert result.exit_code == 0
        assert "reconnect-ok" in result.output
