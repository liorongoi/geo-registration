"""JSON from outside the app (a service's answer, an operator's or a vendor's file)."""

from __future__ import annotations

import json
from typing import Any


def loads(data: str | bytes) -> Any:
    """``json.loads``, with a document nested deeper than Python's recursion limit
    refused as malformed (ValueError, like any other bad JSON), not a RecursionError
    (found by fuzzing, tools/fuzz.py)."""
    try:
        return json.loads(data)
    except RecursionError:
        raise ValueError("the JSON is nested too deeply") from None
