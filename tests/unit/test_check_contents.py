"""tools/check_contents.py looks for things that are in this source."""

from __future__ import annotations

import importlib
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("check_contents", REPO / "tools/check_contents.py")
assert _spec
assert _spec.loader
check = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check)


def test_every_feature_is_told_by_words_of_the_web_app_and_a_module() -> None:
    said = json.loads((REPO / "web/src/i18n/en.json").read_text("utf-8")).values()
    for feature, (module, words) in (check.FEATURES | check.PER_USER).items():
        importlib.import_module(module)
        assert words is None or any(words in text for text in said), feature
