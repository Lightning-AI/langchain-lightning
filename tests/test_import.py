from __future__ import annotations

import langchain_lightning


def test_import_lightning() -> None:
    assert langchain_lightning is not None
