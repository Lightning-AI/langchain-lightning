"""Shared helpers for Lightning live integration tests."""

from __future__ import annotations

import contextlib
import os
import time
from typing import TYPE_CHECKING

import pytest
from lightning_sdk.sandbox import Sandbox, SandboxConfig

from langchain_lightning import LightningSandbox, resume_if_needed

if TYPE_CHECKING:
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


def wait_until_reachable(
    sandbox_id: str,
    *,
    workdir: str = "/",
    timeout_s: float = 180,
    poll_s: float = 2,
) -> LightningSandbox:
    """Resume if needed and poll until shell works (optionally under ``workdir``)."""
    client = sandbox_client()
    deadline = time.monotonic() + timeout_s
    last_err = ""
    while time.monotonic() < deadline:
        try:
            resumed = resume_if_needed(client.get(sandbox_id))
            # Always probe with cwd=/ first so a missing workdir cannot fail the probe.
            root = LightningSandbox(sandbox=resumed, workdir="/")
            if workdir not in {"", "/"}:
                mkdir = root.execute(
                    f"mkdir -p -- {workdir} && test -d {workdir}",
                    timeout=30,
                )
                if mkdir.exit_code != 0:
                    last_err = f"mkdir exit={mkdir.exit_code} out={mkdir.output!r}"
                    time.sleep(poll_s)
                    continue
            backend = LightningSandbox(sandbox=resumed, workdir=workdir or "/")
            probe = backend.execute("echo resume-ready && pwd", timeout=30)
            if probe.exit_code == 0 and "resume-ready" in probe.output:
                return backend
            last_err = f"exit={probe.exit_code} out={probe.output!r}"
        except Exception as exc:  # noqa: BLE001  # platform may 5xx while warming
            last_err = f"{type(exc).__name__}: {exc}"
        time.sleep(poll_s)
    msg = f"sandbox {sandbox_id} not reachable after resume: {last_err}"
    raise TimeoutError(msg)
