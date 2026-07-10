from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from unittest.mock import MagicMock

import pytest

from langchain_lightning import LightningSandbox
from langchain_lightning.sandbox import (
    _PROBE_OK,
    DEFAULT_WORKDIR,
    TIMEOUT_EXIT_CODE,
    ensure_workdir,
    resume_if_needed,
)

if TYPE_CHECKING:
    from lightning_sdk.sandbox import RunCommandOpts

TEST_FILE_PATH = "/root/file.txt"
TEST_TIMEOUT = 7


class FakeCommand:
    def __init__(
        self,
        *,
        output: str = "",
        exit_code: int | None = 0,
        wait_exc: BaseException | None = None,
    ) -> None:
        self._output = output
        self._exit_code = exit_code
        self._wait_exc = wait_exc
        self.kill = MagicMock()

    def wait(
        self,
        *,
        timeout: float | None = None,
        poll_interval: float = 0.5,
    ) -> FakeCommand:
        _ = (timeout, poll_interval)
        if self._wait_exc is not None:
            raise self._wait_exc
        return self

    @property
    def output(self) -> str:
        return self._output

    @property
    def exit_code(self) -> int | None:
        return self._exit_code


CommandHandler = Callable[[str], FakeCommand]


@dataclass
class FakeSandbox:
    sandbox_id: str = "sbx-test"
    handler: CommandHandler | None = None
    start_exc: BaseException | None = None
    files: dict[str, str] = field(default_factory=dict)
    download_b64: str | None = None
    written: dict[str, str] = field(default_factory=dict)
    commands: list[str] = field(default_factory=list)

    def run_command(self, opts: RunCommandOpts) -> FakeCommand:
        if self.start_exc is not None:
            raise self.start_exc
        command = opts.args[-1] if opts.args else opts.cmd
        # LightningSandbox may wrap with ``timeout ... bash -c '...'``.
        if "timeout --signal=KILL" in command and " bash -c " in command:
            # last single-quoted payload
            start = command.rfind(" bash -c ")
            payload = command[start + len(" bash -c ") :].strip()
            quoted = (payload.startswith("'") and payload.endswith("'")) or (
                payload.startswith('"') and payload.endswith('"')
            )
            if quoted:
                command = payload[1:-1]
        self.commands.append(command)
        if self.handler is not None:
            return self.handler(command)
        return FakeCommand(output="", exit_code=0)

    def write_file(self, path: str, content: str) -> None:
        self.written[path] = content

    def read_file(self, path: str) -> str | None:
        if path in self.files:
            return self.files[path]
        if path.startswith("/tmp/.deepagents-download-"):  # noqa: S108
            return self.download_b64
        return None

    def as_backend(
        self,
        *,
        workdir: str = DEFAULT_WORKDIR,
        timeout: int = 30 * 60,
    ) -> LightningSandbox:
        return LightningSandbox(
            sandbox=self,  # type: ignore[arg-type]  # duck-typed fake
            workdir=workdir,
            timeout=timeout,
        )


def test_id_returns_sandbox_id() -> None:
    assert FakeSandbox().as_backend().id == "sbx-test"


def test_get_work_dir_returns_configured_workdir() -> None:
    assert FakeSandbox().as_backend(workdir="/workspace").get_work_dir() == "/workspace"


def test_ensure_workdir_uses_shell_mkdir() -> None:
    sandbox = MagicMock()
    sandbox.run_command.return_value = FakeCommand(output="", exit_code=0)

    ensure_workdir(sandbox, "/workspace")

    sandbox.run_command.assert_called_once()
    opts = sandbox.run_command.call_args.args[0]
    assert opts.cmd == "bash"
    assert "mkdir -p" in opts.args[-1]
    sandbox.mkdir.assert_not_called()


def test_ensure_workdir_falls_back_to_files_api() -> None:
    sandbox = MagicMock()
    sandbox.run_command.side_effect = [
        FakeCommand(output="fail", exit_code=1),
        FakeCommand(output="", exit_code=0),
    ]

    ensure_workdir(sandbox, "/workspace")

    sandbox.mkdir.assert_called_once_with("/workspace")
    assert sandbox.run_command.call_count == 2  # noqa: PLR2004


def test_resume_if_needed_resumes_paused() -> None:
    paused = MagicMock(status="paused", persistent=True, sandbox_id="sbx-1")
    running = MagicMock(status="running", sandbox_id="sbx-1")
    paused.resume.return_value = running

    assert resume_if_needed(paused) is running
    paused.resume.assert_called_once_with()


def test_resume_if_needed_skips_running() -> None:
    running = MagicMock(status="running", sandbox_id="sbx-1")
    assert resume_if_needed(running) is running
    running.resume.assert_not_called()


def test_init_rejects_negative_timeout() -> None:
    with pytest.raises(ValueError, match="timeout must be non-negative"):
        FakeSandbox().as_backend(timeout=-1)


def test_execute_returns_output_and_exit_code() -> None:
    sandbox = FakeSandbox(
        handler=lambda _cmd: FakeCommand(output="hello\n", exit_code=0)
    )
    result = sandbox.as_backend().execute("echo hello")

    assert result.output == "hello\n"
    assert result.exit_code == 0
    assert result.truncated is False
    assert sandbox.commands == ["echo hello"]


def test_execute_threads_cwd_into_run_command() -> None:
    captured: dict[str, object] = {}

    class RecordingSandbox(FakeSandbox):
        def run_command(self, opts: RunCommandOpts) -> FakeCommand:
            captured["cwd"] = opts.cwd
            captured["cmd"] = opts.cmd
            captured["args"] = opts.args
            captured["detached"] = opts.detached
            return FakeCommand(output="", exit_code=0)

    RecordingSandbox().as_backend(workdir="/workspace").execute("ls")

    assert captured["cwd"] == "/workspace"
    assert captured["cmd"] == "bash"
    assert captured["args"][0] == "-c"
    # Positive default timeout wraps with GNU timeout.
    assert "timeout --signal=KILL" in captured["args"][1]
    assert "ls" in captured["args"][1]
    assert captured["detached"] is not True


def test_execute_rejects_negative_timeout() -> None:
    with pytest.raises(ValueError, match="timeout must be non-negative"):
        FakeSandbox().as_backend().execute("echo hi", timeout=-1)


@pytest.mark.parametrize("raw_exit", [124, 137, -1])
def test_execute_timeout_maps_gnu_timeout_exit(raw_exit: int) -> None:
    sandbox = FakeSandbox(
        handler=lambda _cmd: FakeCommand(output="", exit_code=raw_exit)
    )

    result = sandbox.as_backend().execute("sleep 10", timeout=TEST_TIMEOUT)

    assert result.exit_code == TIMEOUT_EXIT_CODE
    assert f"Command timed out after {TEST_TIMEOUT} seconds" in result.output


def test_execute_handles_start_error() -> None:
    sandbox = FakeSandbox(start_exc=RuntimeError("boom"))

    result = sandbox.as_backend().execute("echo hi")

    assert result.exit_code == 1
    assert "Error starting command" in result.output


def test_upload_rejects_relative_path() -> None:
    response = FakeSandbox().as_backend().upload_files([("relative.txt", b"hi")])[0]

    assert response.path == "relative.txt"
    assert response.error == "invalid_path"


def test_upload_writes_base64_sidecar_and_decodes() -> None:
    sandbox = FakeSandbox(handler=lambda _cmd: FakeCommand(output="", exit_code=0))

    response = sandbox.as_backend().upload_files([(TEST_FILE_PATH, b"hi")])[0]

    assert response.path == TEST_FILE_PATH
    assert response.error is None
    # Exactly one sidecar written, containing base64 of the payload.
    assert len(sandbox.written) == 1
    sidecar_content = next(iter(sandbox.written.values()))
    assert base64.b64decode(sidecar_content) == b"hi"
    # A decode command targeting the destination path was issued.
    assert any("base64 -d" in cmd and TEST_FILE_PATH in cmd for cmd in sandbox.commands)


def test_upload_maps_decode_failure() -> None:
    sandbox = FakeSandbox(
        handler=lambda _cmd: FakeCommand(output="bash: Permission denied", exit_code=1)
    )

    response = sandbox.as_backend().upload_files([(TEST_FILE_PATH, b"hi")])[0]

    assert response.error == "permission_denied"


def test_download_rejects_relative_path() -> None:
    response = FakeSandbox().as_backend().download_files(["relative.txt"])[0]

    assert response.error == "invalid_path"
    assert response.content is None


def test_download_missing_file() -> None:
    def handler(command: str) -> FakeCommand:
        if "if [ -d" in command:
            return FakeCommand(output="__DEEPAGENTS_MISSING__", exit_code=0)
        return FakeCommand(output="", exit_code=0)

    response = (
        FakeSandbox(handler=handler).as_backend().download_files([TEST_FILE_PATH])[0]
    )

    assert response.content is None
    assert response.error == "file_not_found"


def test_download_directory() -> None:
    def handler(command: str) -> FakeCommand:
        if "if [ -d" in command:
            return FakeCommand(output="__DEEPAGENTS_DIR__", exit_code=0)
        return FakeCommand(output="", exit_code=0)

    response = (
        FakeSandbox(handler=handler).as_backend().download_files([TEST_FILE_PATH])[0]
    )

    assert response.content is None
    assert response.error == "is_directory"


def test_download_reads_and_decodes_base64() -> None:
    def handler(command: str) -> FakeCommand:
        if "if [ -d" in command:
            return FakeCommand(output=_PROBE_OK, exit_code=0)
        return FakeCommand(output="", exit_code=0)

    sandbox = FakeSandbox(
        handler=handler,
        download_b64=base64.b64encode(b"payload").decode("ascii"),
    )

    response = sandbox.as_backend().download_files([TEST_FILE_PATH])[0]

    assert response.error is None
    assert response.content == b"payload"


def test_download_encode_failure_is_mapped() -> None:
    def handler(command: str) -> FakeCommand:
        if "if [ -d" in command:
            return FakeCommand(output=_PROBE_OK, exit_code=0)
        if command.startswith("base64 "):
            return FakeCommand(output="base64: No such file or directory", exit_code=1)
        return FakeCommand(output="", exit_code=0)

    response = (
        FakeSandbox(handler=handler).as_backend().download_files([TEST_FILE_PATH])[0]
    )

    assert response.content is None
    assert response.error == "file_not_found"
