"""Lightning AI sandbox lifecycle provider for Deep Agents Code."""

from __future__ import annotations

import os
from collections.abc import Callable
from typing import NoReturn

from deepagents_code.integrations.sandbox_provider import (
    SandboxInstallHint,
    SandboxNotFoundError,
    SandboxProvider,
    SandboxProviderMetadata,
)
from lightning_sdk.sandbox import Sandbox, SandboxConfig

from langchain_lightning.sandbox import (
    DEFAULT_TIMEOUT,
    DEFAULT_WORKDIR,
    LightningSandbox,
)

DEFAULT_SANDBOX_TIMEOUT = 30 * 60
"""Default sandbox lifetime in seconds before the control plane auto-stops it."""

DEFAULT_COMMAND_TIMEOUT = DEFAULT_TIMEOUT
"""Default per-command timeout in seconds for the wrapped backend."""

DEFAULT_INSTANCE_TYPE = "cpu-1"
"""Default Lightning instance type for newly created sandboxes."""

DEFAULT_RUNTIME = "python313"
"""Default runtime for new sandboxes.

Deep Agents' file operations (`ls`/`read`/`glob`/`edit`) run `python3` inside the
sandbox, so the default runtime must ship a Python interpreter.
"""

_MILLIS_PER_SECOND = 1000

EnvResolver = Callable[[str], str | None]


def _default_resolve_env_var(name: str) -> str | None:
    if not name.startswith("DEEPAGENTS_CODE_"):
        prefixed = f"DEEPAGENTS_CODE_{name}"
        if prefixed in os.environ:
            return os.environ[prefixed] or None
    return os.environ.get(name) or None


def _resolve_optional_env_var(resolve_env_var: EnvResolver, name: str) -> str | None:
    value = resolve_env_var(name)
    return value or None


def _resolve_int(
    value: int | str | None,
    *,
    name: str,
    default: int,
    allow_zero: bool = False,
) -> int:
    if value is None:
        return default

    try:
        resolved = int(value)
    except (TypeError, ValueError) as exc:
        msg = f"{name} must be an integer number of seconds"
        raise ValueError(msg) from exc

    lower_bound = 0 if allow_zero else 1
    if resolved < lower_bound:
        requirement = "non-negative" if allow_zero else "positive"
        msg = f"{name} must be {requirement}"
        raise ValueError(msg)
    return resolved


def _raise_unsupported_kwargs(kwargs: dict[str, object]) -> NoReturn:
    names = ", ".join(sorted(kwargs))
    msg = f"Received unsupported arguments: {names}"
    raise TypeError(msg)


class LightningProvider(SandboxProvider):
    """Manage Lightning AI sandboxes for Deep Agents Code."""

    _metadata = SandboxProviderMetadata(
        name="lightning",
        working_dir=DEFAULT_WORKDIR,
        install=SandboxInstallHint(kind="package", name="langchain-lightning"),
        supports_sandbox_id=True,
        supports_snapshot_name=True,
        backend_module="langchain_lightning",
    )

    def __init__(self, *, resolve_env_var: EnvResolver | None = None) -> None:
        """Initialize the provider without touching credentials.

        Deep Agents Code may instantiate providers only to read metadata during
        discovery, so credentials are resolved lazily by lifecycle methods.

        Args:
            resolve_env_var: Environment resolver used for provider settings.
        """
        self._resolve_env_var = resolve_env_var or _default_resolve_env_var

    @property
    def metadata(self) -> SandboxProviderMetadata:
        """Return metadata used by Deep Agents Code provider discovery."""
        return self._metadata

    def get_or_create(  # noqa: PLR0913
        self,
        *,
        sandbox_id: str | None = None,
        timeout: int | str | None = None,
        snapshot: str | None = None,
        instance_type: str | None = None,
        runtime: str | None = None,
        workdir: str = DEFAULT_WORKDIR,
        command_timeout: int | str | None = None,
        **kwargs: object,
    ) -> LightningSandbox:
        """Get or create a Lightning sandbox backend.

        Args:
            sandbox_id: Existing Lightning sandbox ID, or `None` to create one.
            timeout: Sandbox lifetime in seconds.
            snapshot: Snapshot ID to restore a new sandbox from.
            instance_type: Lightning instance type for new sandboxes.
            runtime: Runtime image for new sandboxes (must include `python3`).
            workdir: Working directory used by command execution.
            command_timeout: Default command timeout for the backend.
            **kwargs: Unsupported provider options.

        Returns:
            Lightning sandbox backend.

        Raises:
            SandboxNotFoundError: If `sandbox_id` does not exist.
            TypeError: If unsupported provider options are passed.
            ValueError: If credentials or timeout settings are invalid.
        """
        if kwargs:
            _raise_unsupported_kwargs(kwargs)

        client = self._client()
        default_command_timeout = _resolve_int(
            command_timeout,
            name="command_timeout",
            default=DEFAULT_COMMAND_TIMEOUT,
            allow_zero=True,
        )

        if sandbox_id is not None:
            try:
                sandbox = client.get(sandbox_id)
            except Exception as exc:  # SDK not-found taxonomy varies
                raise SandboxNotFoundError(sandbox_id) from exc
        else:
            sandbox_timeout = self._resolve_sandbox_timeout(timeout)
            resolved_instance_type = instance_type or _resolve_optional_env_var(
                self._resolve_env_var, "LIGHTNING_SANDBOX_INSTANCE_TYPE"
            )
            resolved_runtime = runtime or _resolve_optional_env_var(
                self._resolve_env_var, "LIGHTNING_SANDBOX_RUNTIME"
            )
            sandbox = client.create(
                instance_type=resolved_instance_type or DEFAULT_INSTANCE_TYPE,
                runtime=resolved_runtime or DEFAULT_RUNTIME,
                snapshot_id=snapshot,
                timeout=sandbox_timeout * _MILLIS_PER_SECOND,
            )

        return LightningSandbox(
            sandbox=sandbox,
            workdir=workdir,
            timeout=default_command_timeout,
        )

    def delete(self, *, sandbox_id: str, **kwargs: object) -> None:
        """Delete a Lightning sandbox.

        Args:
            sandbox_id: Lightning sandbox ID.
            **kwargs: Unsupported provider options.

        Raises:
            SandboxNotFoundError: If `sandbox_id` does not exist.
            TypeError: If unsupported provider options are passed.
            ValueError: If credentials are missing.
        """
        if kwargs:
            _raise_unsupported_kwargs(kwargs)
        client = self._client()
        try:
            sandbox = client.get(sandbox_id)
        except Exception as exc:  # SDK not-found taxonomy varies
            raise SandboxNotFoundError(sandbox_id) from exc
        sandbox.delete()

    def _client(self) -> Sandbox:
        api_key = _resolve_optional_env_var(
            self._resolve_env_var, "LIGHTNING_API_KEY"
        ) or _resolve_optional_env_var(
            self._resolve_env_var, "LIGHTNING_SANDBOX_API_KEY"
        )
        if not api_key:
            msg = (
                "No Lightning API key found. Set LIGHTNING_API_KEY or "
                "DEEPAGENTS_CODE_LIGHTNING_API_KEY."
            )
            raise ValueError(msg)
        base_url = _resolve_optional_env_var(
            self._resolve_env_var, "LIGHTNING_CLOUD_URL"
        )
        return Sandbox(SandboxConfig(api_key=api_key, base_url=base_url))

    def _resolve_sandbox_timeout(self, timeout: int | str | None) -> int:
        env_timeout = (
            None
            if timeout is not None
            else _resolve_optional_env_var(
                self._resolve_env_var, "LIGHTNING_SANDBOX_TIMEOUT"
            )
        )
        return _resolve_int(
            timeout if timeout is not None else env_timeout,
            name="timeout",
            default=DEFAULT_SANDBOX_TIMEOUT,
        )
