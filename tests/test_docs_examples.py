"""The client examples in the docs read the fields the API returns."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parent.parent / "docs"
FENCE = re.compile(r"```python\n(.*?)```", re.DOTALL)


def _functions(source: str) -> list[str]:
    return re.split(r"\n(?=\s*(?:async\s+)?def\s)", source)


@pytest.mark.parametrize("page", sorted(DOCS.rglob("*.mdx")), ids=lambda p: p.name)
def test_search_examples_read_results_not_items(page: Path) -> None:
    for block in FENCE.findall(page.read_text(encoding="utf-8")):
        for fn in _functions(block):
            if '"/vault/search' in fn:
                assert '["items"]' not in fn, f"{page.name}: search responses carry `results`"
