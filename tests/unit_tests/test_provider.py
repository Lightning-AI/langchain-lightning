from __future__ import annotations

from importlib.metadata import entry_points
from typing import TYPE_CHECKING
from unittest.mock import MagicMock, patch

import pytest

from langchain_lightning import LightningSandbox
from langchain_lightning.provider import (
    DEFAULT_WORKDIR,
    LightningProvider,
)

if TYPE_CHECKING:
    from collections.abc import Callable

SECONDS = 120
MILLIS_PER_SECOND = 1000


def _resolver(values: dict[str, str]) -> Callable[[str], str | None]:
    return values.get


def test_entry_point_loads_provider() -> None:
    entries = entry_points(group="deepagents_code.sandbox_providers")
    entry = next(item for item in entries if item.name == "lightning")

    assert entry.value == "langchain_lightning.provider:LightningProvider"
    assert entry.load() is LightningProvider


def test_provider_metadata_does_not_require_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LIGHTNING_API_KEY", raising=False)
    monkeypatch.delenv("LIGHTNING_SANDBOX_API_KEY", raising=False)

    metadata = LightningProvider().metadata

    assert metadata.name == "lightning"
    assert metadata.working_dir == DEFAULT_WORKDIR
    assert metadata.supports_sandbox_id is True
    assert metadata.supports_snapshot_name is True
    assert metadata.backend_module == "langchain_lightning"
    assert metadata.install is not None
    assert metadata.install.kind == "package"
    assert metadata.install.name == "langchain-lightning"


def test_get_or_create_requires_api_key() -> None:
    provider = LightningProvider(resolve_env_var=_resolver({}))

    with pytest.raises(ValueError, match="LIGHTNING_API_KEY"):
        provider.get_or_create()


def test_get_or_create_creates_sandbox_with_timeout_in_millis() -> None:
    created = MagicMock(sandbox_id="sbx-new", status="running")
    provider = LightningProvider(resolve_env_var=_resolver({"LIGHTNING_API_KEY": "k"}))

    with (
        patch("langchain_lightning.provider.Sandbox") as sandbox_cls,
        patch("langchain_lightning.provider.ensure_workdir") as ensure_workdir,
    ):
        sandbox_cls.return_value.create.return_value = created
        backend = provider.get_or_create(timeout=SECONDS)

        assert isinstance(backend, LightningSandbox)
        assert backend.id == "sbx-new"
        create_kwargs = sandbox_cls.return_value.create.call_args.kwargs
        assert create_kwargs["timeout"] == SECONDS * MILLIS_PER_SECOND
        assert create_kwargs["runtime"] == "python313"
        assert create_kwargs["instance_type"] == "cpu-1"
        assert create_kwargs["persistent"] is False
        assert "image" not in create_kwargs
        ensure_workdir.assert_called_once_with(created, DEFAULT_WORKDIR)


def test_get_or_create_uses_image_instead_of_runtime() -> None:
    created = MagicMock(sandbox_id="sbx-img", status="running")
    provider = LightningProvider(resolve_env_var=_resolver({"LIGHTNING_API_KEY": "k"}))

    with (
        patch("langchain_lightning.provider.Sandbox") as sandbox_cls,
        patch("langchain_lightning.provider.ensure_workdir"),
    ):
        sandbox_cls.return_value.create.return_value = created
        provider.get_or_create(image="ghcr.io/example/dev:latest", persistent=True)

        create_kwargs = sandbox_cls.return_value.create.call_args.kwargs
        assert create_kwargs["image"] == "ghcr.io/example/dev:latest"
        assert create_kwargs["persistent"] is True
        assert "runtime" not in create_kwargs


def test_get_or_create_rejects_runtime_and_image_together() -> None:
    provider = LightningProvider(resolve_env_var=_resolver({"LIGHTNING_API_KEY": "k"}))

    with (
        patch("langchain_lightning.provider.Sandbox"),
        pytest.raises(ValueError, match="mutually exclusive"),
    ):
        provider.get_or_create(
            runtime="python313",
            image="ghcr.io/example/dev:latest",
        )


def test_get_or_create_attaches_to_existing_sandbox() -> None:
    existing = MagicMock(sandbox_id="sbx-existing", status="running", persistent=True)
    provider = LightningProvider(resolve_env_var=_resolver({"LIGHTNING_API_KEY": "k"}))

    with (
        patch("langchain_lightning.provider.Sandbox") as sandbox_cls,
        patch("langchain_lightning.provider.ensure_workdir") as ensure_workdir,
    ):
        sandbox_cls.return_value.get.return_value = existing
        backend = provider.get_or_create(sandbox_id="sbx-existing")

        assert backend.id == "sbx-existing"
        sandbox_cls.return_value.get.assert_called_once_with("sbx-existing")
        sandbox_cls.return_value.create.assert_not_called()
        existing.resume.assert_not_called()
        ensure_workdir.assert_called_once_with(existing, DEFAULT_WORKDIR)


def test_get_or_create_resumes_paused_sandbox() -> None:
    paused = MagicMock(sandbox_id="sbx-paused", status="paused", persistent=True)
    resumed = MagicMock(sandbox_id="sbx-paused", status="running", persistent=True)
    paused.resume.return_value = resumed
    provider = LightningProvider(resolve_env_var=_resolver({"LIGHTNING_API_KEY": "k"}))

    with (
        patch("langchain_lightning.provider.Sandbox") as sandbox_cls,
        patch("langchain_lightning.provider.ensure_workdir") as ensure_workdir,
    ):
        sandbox_cls.return_value.get.return_value = paused
        backend = provider.get_or_create(sandbox_id="sbx-paused", workdir="/workspace")

        paused.resume.assert_called_once_with()
        ensure_workdir.assert_called_once_with(resumed, "/workspace")
        assert backend.id == "sbx-paused"
        assert backend.get_work_dir() == "/workspace"


def test_get_or_create_rejects_unsupported_kwargs() -> None:
    provider = LightningProvider(resolve_env_var=_resolver({"LIGHTNING_API_KEY": "k"}))

    with pytest.raises(TypeError, match="Received unsupported arguments: purpose"):
        provider.get_or_create(purpose="test")


def test_delete_rejects_unsupported_kwargs() -> None:
    provider = LightningProvider(resolve_env_var=_resolver({"LIGHTNING_API_KEY": "k"}))

    with pytest.raises(TypeError, match="Received unsupported arguments: force"):
        provider.delete(sandbox_id="sbx-1", force=True)


def test_delete_deletes_sandbox() -> None:
    existing = MagicMock(sandbox_id="sbx-1")
    provider = LightningProvider(resolve_env_var=_resolver({"LIGHTNING_API_KEY": "k"}))

    with patch("langchain_lightning.provider.Sandbox") as sandbox_cls:
        sandbox_cls.return_value.get.return_value = existing
        provider.delete(sandbox_id="sbx-1")

        existing.delete.assert_called_once_with()
