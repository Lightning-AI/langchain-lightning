"""Shared fixtures for Lightning live integration tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from tests.integration_tests.helpers import (
    create_test_sandbox,
    safe_delete,
    sandbox_client,
)

if TYPE_CHECKING:
    from collections.abc import Iterator

    from lightning_sdk.sandbox import Sandbox, SandboxInstance


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Run pause/resume first so it is not starved by long standard suites."""

    def _key(item: pytest.Item) -> tuple[int, str]:
        # 0 = pause/resume lifecycle (needs a healthy control plane)
        # 1 = everything else
        node = item.nodeid
        if "PauseResume" in node:
            return (0, node)
        return (1, node)

    items.sort(key=_key)


@pytest.fixture
def lightning_client() -> Sandbox:
    return sandbox_client()


@pytest.fixture
def ephemeral_sandbox() -> Iterator[SandboxInstance]:
    """Yield a non-persistent sandbox and always delete it."""
    instance = create_test_sandbox(
        persistent=False, name="langchain-lightning-ephemeral"
    )
    try:
        yield instance
    finally:
        safe_delete(instance)


@pytest.fixture
def persistent_sandbox() -> Iterator[SandboxInstance]:
    """Yield a persistent sandbox and always delete it."""
    instance = create_test_sandbox(
        persistent=True, name="langchain-lightning-persistent"
    )
    try:
        yield instance
    finally:
        safe_delete(instance)
