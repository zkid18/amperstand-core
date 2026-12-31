"""The examples in the feeds reference have the fields the server returns."""

from __future__ import annotations

import importlib
import json
import re
import typing
from pathlib import Path

import pytest
from pydantic import BaseModel

feeds = importlib.import_module("amperstand_core.server.feed_api.router")

DOC = Path(__file__).parents[2] / "docs" / "api-reference" / "feeds.mdx"
MODELS = {
    "POST /feeds/preview": feeds.FeedPreviewResponse,
    "POST /feeds/register": feeds.FeedListItem,
    "GET /feeds": feeds.FeedListResponse,
    "POST /feeds/sync": feeds.FeedSyncResponse,
    "POST /feeds/ingest": feeds.FeedIngestResponse,
}


def _examples() -> dict[str, list[dict]]:
    """The JSON blocks under each `## ` heading."""
    found: dict[str, list[dict]] = {}
    for section in re.split(r"^## ", DOC.read_text(), flags=re.M)[1:]:
        heading = section.splitlines()[0].strip()
        found[heading] = [json.loads(b) for b in re.findall(r"```json\n(.*?)```", section, flags=re.S)]
    return found


def _same_fields(example: dict, model: type[BaseModel]) -> None:
    assert set(example) == set(model.model_fields), model.__name__
    for name, field in model.model_fields.items():
        inner = typing.get_args(field.annotation)
        if inner and isinstance(inner[0], type) and issubclass(inner[0], BaseModel):
            for sub in example[name]:
                _same_fields(sub, inner[0])


@pytest.mark.parametrize("heading", MODELS)
def test_an_example_has_the_fields_the_server_returns(heading: str) -> None:
    (example,) = _examples()[heading]
    MODELS[heading].model_validate(example)
    _same_fields(example, MODELS[heading])
