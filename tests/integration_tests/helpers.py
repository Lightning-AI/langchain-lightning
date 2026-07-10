"""Shared helpers for Lightning live integration tests."""

from __future__ import annotations

import contextlib
import os
import shlex
import time
from typing import TYPE_CHECKING

import pytest
from lightning_sdk.sandbox import Sandbox, SandboxConfig

from langchain_lightning import LightningSandbox, resume_if_needed

if TYPE_CHECKING:
    from deepagents.backends.protocol import ExecuteResponse
    from lightning_sdk.sandbox import SandboxInstance

# Control-plane sandbox lifetime (ms). Keep comfortably above the suite budget.
SANDBOX_TIMEOUT_MS = 60 * 60 * 1000
DEFAULT_INSTANCE_TYPE = "cpu-1"
DEFAULT_RUNTIME = "python313"


def api_key() -> str | None:
    return os.environ.get("LIGHTNING_API_KEY") or os.environ.get(
        "LIGHTNING_SANDBOX_API_KEY"
    )


def require_api_key() -> str:
    key = api_key()
    if not key:
        pytest.skip(
            "Missing LIGHTNING_API_KEY (or LIGHTNING_SANDBOX_API_KEY) for live tests"
        )
    return key


def sandbox_client() -> Sandbox:
    return Sandbox(SandboxConfig(api_key=require_api_key()))


def create_test_sandbox(
    *,
    persistent: bool = False,
    runtime: str | None = None,
    name: str | None = None,
) -> SandboxInstance:
    """Create a sandbox for a live test and return the raw SDK handle."""
    client = sandbox_client()
    kwargs: dict[str, object] = {
        "instance_type": os.environ.get(
            "LIGHTNING_SANDBOX_INSTANCE_TYPE", DEFAULT_INSTANCE_TYPE
        ),
        "runtime": runtime
        or os.environ.get("LIGHTNING_SANDBOX_RUNTIME", DEFAULT_RUNTIME),
        "timeout": SANDBOX_TIMEOUT_MS,
        "persistent": persistent,
        "network_policy": "allow-all",
    }
    if name:
        kwargs["name"] = name
    return client.create(**kwargs)


def safe_delete(instance: SandboxInstance | None) -> None:
    """Best-effort sandbox deletion for fixture/test cleanup."""
    if instance is None:
        return
    with contextlib.suppress(Exception):
        instance.delete()


def safe_delete_id(sandbox_id: str) -> None:
    """Best-effort delete by id (after stop/resume the original handle may be stale)."""
    with contextlib.suppress(Exception):
        sandbox_client().get(sandbox_id).delete()


def wait_until_status(
    client: Sandbox,
    sandbox_id: str,
    *,
    wanted: set[str],
    timeout_s: float = 180,
    poll_s: float = 2,
) -> str:
    """Poll until sandbox status is one of ``wanted``; return the status."""
    deadline = time.monotonic() + timeout_s
    status = ""
    while time.monotonic() < deadline:
        current = client.get(sandbox_id)
        status = (current.status or "").lower()
        if status in wanted:
            return status
        time.sleep(poll_s)
    msg = f"sandbox {sandbox_id} status {status!r} not in {wanted} within {timeout_s}s"
    raise TimeoutError(msg)


def _fresh_backend(sandbox_id: str, workdir: str) -> LightningSandbox:
    """Re-fetch + resume and wrap a backend (never reuse a stale handle)."""
    resumed = resume_if_needed(sandbox_client().get(sandbox_id))
    return LightningSandbox(sandbox=resumed, workdir=workdir)


def _command_ok(result: ExecuteResponse, contains: str | None) -> bool:
    if result.exit_code != 0:
        return False
    if contains is None:
        return True
    return contains in (result.output or "")


def wait_until_command(  # noqa: PLR0913  # explicit wait knobs for flaky resume
    sandbox_id: str,
    command: str,
    *,
    workdir: str = "/",
    contains: str | None = None,
    timeout_s: float = 300,
    poll_s: float = 3,
) -> tuple[LightningSandbox, ExecuteResponse]:
    """Resume/re-fetch until ``command`` succeeds twice on the same backend.

    Post-resume the agent is often unreachable for a few seconds. We re-fetch
    each attempt, then require two successful executes on that same handle so
    the returned backend is usable by the next assertion.
    """
    deadline = time.monotonic() + timeout_s
    last_err = ""
    quoted_wd = shlex.quote(workdir)

    while time.monotonic() < deadline:
        try:
            root = _fresh_backend(sandbox_id, "/")
            if workdir not in {"", "/"}:
                mkdir_cmd = f"mkdir -p -- {quoted_wd} && test -d {quoted_wd}"
                mkdir = root.execute(mkdir_cmd, timeout=60)
                if not _command_ok(mkdir, None):
                    last_err = f"mkdir exit={mkdir.exit_code} out={mkdir.output!r}"
                    time.sleep(poll_s)
                    continue

            backend = _fresh_backend(sandbox_id, workdir or "/")
            first = backend.execute(command, timeout=60)
            if not _command_ok(first, contains):
                last_err = f"first exit={first.exit_code} out={first.output!r}"
                time.sleep(poll_s)
                continue

            # Same handle must stay healthy for a follow-up call.
            second = backend.execute(command, timeout=60)
            if _command_ok(second, contains):
                return backend, second
            last_err = f"second exit={second.exit_code} out={second.output!r}"
        except Exception as exc:  # noqa: BLE001  # platform may 5xx while warming
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(poll_s)

    msg = (
        f"sandbox {sandbox_id} command not ready within {timeout_s}s "
        f"(cmd={command!r}): {last_err}"
    )
    raise TimeoutError(msg)


def wait_until_reachable(
    sandbox_id: str,
    *,
    workdir: str = "/",
    timeout_s: float = 300,
    poll_s: float = 3,
) -> LightningSandbox:
    """Resume if needed and poll until shell works under ``workdir``."""
    backend, _ = wait_until_command(
        sandbox_id,
        "echo resume-ready && pwd",
        workdir=workdir,
        contains="resume-ready",
        timeout_s=timeout_s,
        poll_s=poll_s,
    )
    return backend


def wait_for_snapshot_ready(
    client: Sandbox,
    snapshot_id: str,
    *,
    timeout_s: float = 180,
    poll_s: float = 2,
) -> None:
    """Poll until an auto-snapshot from stop() is ready (no-op if id empty)."""
    if not snapshot_id:
        return
    deadline = time.monotonic() + timeout_s
    last = ""
    while time.monotonic() < deadline:
        try:
            snap = client.get_snapshot(snapshot_id)
            last = snap.status or ""
            if last == "ready":
                return
            if last == "failed":
                break
        except Exception as exc:  # noqa: BLE001
            last = f"{type(exc).__name__}: {exc}"
        time.sleep(poll_s)
    if last == "failed":
        msg = f"snapshot {snapshot_id} failed"
        raise RuntimeError(msg)
    msg = f"snapshot {snapshot_id} not ready within {timeout_s}s (last={last!r})"
    raise TimeoutError(msg)
