from __future__ import annotations

import os
from typing import TYPE_CHECKING

import pytest
from langchain_tests.integration_tests import SandboxIntegrationTests
from lightning_sdk.sandbox import Sandbox, SandboxConfig

from langchain_lightning import LightningSandbox

if TYPE_CHECKING:
    from collections.abc import Iterator

    from deepagents.backends.protocol import SandboxBackendProtocol

SANDBOX_TIMEOUT_MS = 60 * 60 * 1000


def _api_key() -> str | None:
    return os.environ.get("LIGHTNING_API_KEY") or os.environ.get(
        "LIGHTNING_SANDBOX_API_KEY"
    )


class TestLightningSandboxStandard(SandboxIntegrationTests):
    @pytest.fixture(scope="class")
    def sandbox(self) -> Iterator[SandboxBackendProtocol]:
        api_key = _api_key()
        if not api_key:
            pytest.skip(
                "Missing secrets for Lightning integration test: set LIGHTNING_API_KEY"
            )

        client = Sandbox(SandboxConfig(api_key=api_key))
        instance = client.create(
            instance_type=os.environ.get("LIGHTNING_SANDBOX_INSTANCE_TYPE", "cpu-1"),
            runtime=os.environ.get("LIGHTNING_SANDBOX_RUNTIME", "python313"),
            timeout=SANDBOX_TIMEOUT_MS,
        )
        backend = LightningSandbox(sandbox=instance)
        try:
            yield backend
        finally:
            instance.delete()
