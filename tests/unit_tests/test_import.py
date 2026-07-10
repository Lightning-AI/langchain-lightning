from __future__ import annotations

import langchain_lightning
from langchain_lightning import LightningSandbox


def test_import_lightning() -> None:
    assert langchain_lightning is not None


def test_lightning_sandbox_is_exported() -> None:
    assert LightningSandbox is not None
