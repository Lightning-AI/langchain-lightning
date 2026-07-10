"""Lightning AI sandbox backend implementation.

[`LightningSandbox`][langchain_lightning.sandbox.LightningSandbox] adapts an
existing [`lightning_sdk.sandbox`][] sandbox instance to the Deep Agents
sandbox backend protocol.

It implements the three primitives Deep Agents needs — `execute`,
`upload_files`, and `download_files` — and inherits everything else
(`ls`/`read`/`write`/`edit`/`grep`/`glob`/`delete`, plus their async variants)
from `BaseSandbox`, which derives them from those primitives via shell commands.

Lightning's native file API (`write_file`/`read_file`) is text-only, so file
transfer is bridged through base64 to preserve arbitrary binary content: uploads
stage a base64 sidecar and decode it in-sandbox; downloads encode in-sandbox and
read the sidecar back.
"""

from __future__ import annotations

import base64
import binascii
import logging
import shlex
import time
import uuid
from pathlib import PurePosixPath
from typing import TYPE_CHECKING

from deepagents.backends.protocol import (
    FILE_NOT_FOUND,
    INVALID_PATH,
    IS_DIRECTORY,
    PERMISSION_DENIED,
    ExecuteResponse,
    FileDownloadResponse,
    FileOperationError,
    FileUploadResponse,
)
from deepagents.backends.sandbox import BaseSandbox
from lightning_sdk.sandbox import RunCommandOpts

if TYPE_CHECKING:
    from lightning_sdk.sandbox import SandboxInstance

logger = logging.getLogger(__name__)

DEFAULT_WORKDIR = "/root"
"""Default working directory for command execution inside a Lightning sandbox.

The curated ``python313`` runtime uses ``/root`` as the writable home. Callers
that prefer another path (e.g. ``/workspace``) can pass ``workdir=`` and
:func:`~langchain_lightning.provider.ensure_workdir` will create it.
"""

DEFAULT_TIMEOUT = 30 * 60
"""Default per-command timeout in seconds when `execute()` gets no explicit timeout."""

TIMEOUT_EXIT_CODE = 124
"""Exit code returned when a command exceeds its timeout (matches GNU `timeout`)."""

_PROBE_IS_DIR = "__DEEPAGENTS_DIR__"
_PROBE_MISSING = "__DEEPAGENTS_MISSING__"
_PROBE_NO_READ = "__DEEPAGENTS_NOREAD__"
_PROBE_OK = "__DEEPAGENTS_OK__"

_RESUME_STATUSES = frozenset({"paused", "stopped", "idle"})
_RUNNING_STATUSES = frozenset({"running", "ready"})


def _classify_fs_error(output: str) -> FileOperationError | str:
    """Map a shell filesystem error message to a Deep Agents file error.

    Recognized POSIX phrasings map to a `FileOperationError` literal; anything
    else is surfaced verbatim so auth/transport failures are not masked as a
    missing file.

    Args:
        output: Combined command output from a failed file operation.

    Returns:
        A `FileOperationError` literal for known conditions, or the stripped
        original message otherwise.
    """
    message = output.strip()
    lowered = message.lower()
    if "is a directory" in lowered:
        return IS_DIRECTORY
    if "permission denied" in lowered:
        return PERMISSION_DENIED
    if "no such file" in lowered or "not found" in lowered:
        return FILE_NOT_FOUND
    return message or FILE_NOT_FOUND


def ensure_workdir(sandbox: SandboxInstance, workdir: str) -> None:
    """Create ``workdir`` inside the sandbox if it does not already exist.

    Prefer shell ``mkdir -p`` so the directory is real on the sandbox rootfs
    (required for ``cwd=`` on ``run_command``). Retries on transient API /
    agent-unreachable errors that can occur right after resume.

    Args:
        sandbox: Live Lightning sandbox instance.
        workdir: Absolute directory path to ensure.

    Raises:
        ValueError: If ``workdir`` is not absolute.
        RuntimeError: If the directory cannot be created.
    """
    if not workdir.startswith("/"):
        msg = f"workdir must be an absolute path, got {workdir!r}"
        raise ValueError(msg)

    quoted = shlex.quote(workdir)
    mkdir_script = f"mkdir -p -- {quoted} && test -d {quoted}"
    last_err: str | BaseException = "unknown error"
    for attempt in range(8):
        try:
            result = sandbox.run_command(
                RunCommandOpts(cmd="bash", args=["-c", mkdir_script])
            )
            if result.exit_code in (0, None):
                return
            last_err = result.output or f"exit {result.exit_code}"
        except Exception as exc:  # noqa: BLE001  # transient agent / API errors
            last_err = exc
            logger.debug(
                "ensure_workdir attempt %s failed for %s: %s",
                attempt,
                workdir,
                exc,
                exc_info=True,
            )
        try:
            sandbox.mkdir(workdir)
        except Exception:  # noqa: BLE001  # API may raise on exists / not supported
            logger.debug("Lightning mkdir API failed for %s", workdir, exc_info=True)
        time.sleep(min(0.5 * (2**attempt), 4.0))

    msg = f"Failed to create workdir {workdir}: {last_err}"
    raise RuntimeError(msg)


def resume_if_needed(sandbox: SandboxInstance) -> SandboxInstance:
    """Resume a stopped/paused persistent sandbox so it is ready for commands.

    No-op when the sandbox is already running. Useful when reconnecting to a
    durable sandbox by id across agent runs.

    Args:
        sandbox: Sandbox handle from ``Sandbox.get`` / ``Sandbox.create``.

    Returns:
        The same sandbox (possibly after ``resume()``) in a running state.
    """
    status = (sandbox.status or "").lower()
    if status in _RUNNING_STATUSES:
        return sandbox
    if status in _RESUME_STATUSES or bool(getattr(sandbox, "persistent", False)):
        logger.info(
            "Resuming Lightning sandbox %s (status=%s)",
            sandbox.sandbox_id,
            status or "unknown",
        )
        return sandbox.resume()
    return sandbox


class LightningSandbox(BaseSandbox):
    """Sandbox backend that operates on an existing Lightning AI sandbox.

    Wraps a live [`SandboxInstance`][lightning_sdk.sandbox.SandboxInstance]. The
    caller owns the sandbox lifecycle: create/get it via the Lightning SDK, wrap
    it here, and delete it when done.
    """

    enable_capture_offload: bool = False

    def __init__(
        self,
        *,
        sandbox: SandboxInstance,
        workdir: str = DEFAULT_WORKDIR,
        timeout: int = DEFAULT_TIMEOUT,
    ) -> None:
        """Create a backend wrapping an existing Lightning sandbox.

        Args:
            sandbox: Existing Lightning sandbox instance to wrap.
            workdir: Working directory used for command execution.
            timeout: Default command timeout in seconds used when `execute()` is
                called without an explicit `timeout`. A timeout of 0 waits
                indefinitely; negative values are rejected.

        Raises:
            ValueError: If `timeout` is negative.
        """
        if timeout < 0:
            msg = f"timeout must be non-negative, got {timeout}"
            raise ValueError(msg)
        self._sandbox = sandbox
        self._workdir = workdir
        self._default_timeout = timeout

    @property
    def id(self) -> str:
        """Return the Lightning sandbox id."""
        return self._sandbox.sandbox_id

    @property
    def sandbox(self) -> SandboxInstance:
        """Return the underlying Lightning sandbox instance."""
        return self._sandbox

    def get_work_dir(self) -> str:
        """Return the configured working directory for shell commands.

        Exposed for hosts (e.g. Open SWE) that resolve repo paths relative to
        the sandbox workdir.
        """
        return self._workdir

    def execute(
        self,
        command: str,
        *,
        timeout: int | None = None,
    ) -> ExecuteResponse:
        """Execute a shell command inside the sandbox.

        When a positive timeout is set, the command is wrapped with GNU
        ``timeout`` and run synchronously so per-command deadlines are
        enforced without detach/poll races. On timeout a ``124`` exit code is
        returned. Pass ``timeout=0`` to wait indefinitely with no wrapper.

        Args:
            command: Shell command string to execute.
            timeout: Maximum time in seconds to wait for the command to complete.
                If `None`, uses the backend's default timeout. A timeout of 0
                waits indefinitely.

        Returns:
            `ExecuteResponse` with combined output, exit code, and truncation
            flag.

        Raises:
            ValueError: If the effective timeout is negative.
        """
        effective_timeout = timeout if timeout is not None else self._default_timeout
        if effective_timeout < 0:
            msg = f"timeout must be non-negative, got {effective_timeout}"
            raise ValueError(msg)
        # Enforce per-command timeouts with GNU ``timeout`` when possible so we
        # can use the synchronous run_command path (more reliable than detach +
        # poll on some runtimes). ``timeout=0`` means wait indefinitely.
        if effective_timeout and effective_timeout > 0:
            wrapped = (
                f"timeout --signal=KILL {int(effective_timeout)}s "
                f"bash -c {shlex.quote(command)}"
            )
        else:
            wrapped = command

        try:
            cmd = self._sandbox.run_command(
                RunCommandOpts(
                    cmd="bash",
                    args=["-c", wrapped],
                    cwd=self._workdir,
                )
            )
        except Exception as exc:  # noqa: BLE001  # SDK error taxonomy varies; keep the agent alive
            return ExecuteResponse(
                output=f"Error starting command ({type(exc).__name__}): {exc}",
                exit_code=1,
                truncated=False,
            )

        exit_code = cmd.exit_code if cmd.exit_code is not None else 0
        output = cmd.output or ""
        # GNU timeout: 124 (default), 137 (--signal=KILL). Some runtimes surface -1.
        timed_out = {124, 137, -1}
        if effective_timeout and effective_timeout > 0 and exit_code in timed_out:
            return ExecuteResponse(
                output=output or f"Command timed out after {effective_timeout} seconds",
                exit_code=TIMEOUT_EXIT_CODE,
                truncated=False,
            )
        return ExecuteResponse(
            output=output,
            exit_code=exit_code,
            truncated=False,
        )

    def upload_files(self, files: list[tuple[str, bytes]]) -> list[FileUploadResponse]:
        """Upload files into the sandbox.

        Each file's bytes are base64-encoded, staged as a sidecar via Lightning's
        text file API, then decoded to the destination in-sandbox so arbitrary
        binary content survives. Parent directories are created as needed.

        Args:
            files: `(path, content)` pairs to write. Paths must be absolute.

        Returns:
            Upload responses in the same order as `files`.
        """
        return [self._upload_one(path, content) for path, content in files]

    def _upload_one(self, path: str, content: bytes) -> FileUploadResponse:
        if not path.startswith("/"):
            return FileUploadResponse(path=path, error=INVALID_PATH)

        encoded = base64.b64encode(content).decode("ascii")
        sidecar = f"/tmp/.deepagents-upload-{uuid.uuid4().hex}.b64"  # noqa: S108
        try:
            self._sandbox.write_file(sidecar, encoded)
        except Exception as exc:  # noqa: BLE001  # provider exceptions vary by SDK version
            return FileUploadResponse(path=path, error=str(exc) or FILE_NOT_FOUND)

        parent = str(PurePosixPath(path).parent)
        decode = (
            f"mkdir -p {shlex.quote(parent)} && "
            f"base64 -d {shlex.quote(sidecar)} > {shlex.quote(path)}"
        )
        cleanup = f"rm -f {shlex.quote(sidecar)}"
        result = self.execute(f"{decode}; __da_rc=$?; {cleanup}; exit $__da_rc")
        if result.exit_code != 0:
            return FileUploadResponse(
                path=path, error=_classify_fs_error(result.output)
            )
        return FileUploadResponse(path=path, error=None)

    def download_files(self, paths: list[str]) -> list[FileDownloadResponse]:
        """Download files from the sandbox.

        Files are base64-encoded in-sandbox and the encoding is read back via
        Lightning's text file API, then decoded locally so arbitrary binary
        content survives.

        Args:
            paths: Absolute sandbox file paths to download.

        Returns:
            Download responses in the same order as `paths`.
        """
        return [self._download_one(path) for path in paths]

    def _download_one(self, path: str) -> FileDownloadResponse:  # noqa: PLR0911
        if not path.startswith("/"):
            return FileDownloadResponse(path=path, content=None, error=INVALID_PATH)

        quoted = shlex.quote(path)
        probe = self.execute(
            f"if [ -d {quoted} ]; then echo {_PROBE_IS_DIR}; "
            f"elif [ ! -e {quoted} ]; then echo {_PROBE_MISSING}; "
            f"elif [ ! -r {quoted} ]; then echo {_PROBE_NO_READ}; "
            f"else echo {_PROBE_OK}; fi"
        )
        marker = probe.output.strip().splitlines()[-1] if probe.output.strip() else ""
        if marker == _PROBE_IS_DIR:
            return FileDownloadResponse(path=path, content=None, error=IS_DIRECTORY)
        if marker == _PROBE_MISSING:
            return FileDownloadResponse(path=path, content=None, error=FILE_NOT_FOUND)
        if marker == _PROBE_NO_READ:
            return FileDownloadResponse(
                path=path, content=None, error=PERMISSION_DENIED
            )
        if marker != _PROBE_OK:
            return FileDownloadResponse(
                path=path,
                content=None,
                error=_classify_fs_error(probe.output),
            )

        sidecar = f"/tmp/.deepagents-download-{uuid.uuid4().hex}.b64"  # noqa: S108
        quoted_sidecar = shlex.quote(sidecar)
        encode = self.execute(f"base64 {quoted} > {quoted_sidecar}")
        if encode.exit_code != 0:
            self.execute(f"rm -f {quoted_sidecar}")
            return FileDownloadResponse(
                path=path,
                content=None,
                error=_classify_fs_error(encode.output),
            )

        try:
            encoded = self._sandbox.read_file(sidecar)
        except Exception as exc:  # noqa: BLE001  # provider exceptions vary by SDK version
            return FileDownloadResponse(path=path, content=None, error=str(exc))
        finally:
            self.execute(f"rm -f {quoted_sidecar}")

        if encoded is None:
            return FileDownloadResponse(path=path, content=None, error=FILE_NOT_FOUND)

        try:
            content = base64.b64decode("".join(encoded.split()))
        except (binascii.Error, ValueError):
            return FileDownloadResponse(
                path=path,
                content=None,
                error="failed to decode file content",
            )
        return FileDownloadResponse(path=path, content=content, error=None)
