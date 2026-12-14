"""Licence tags (SRS FR-SRC-004): recorded and shown, never enforced."""

from __future__ import annotations

import pydantic
import pytest

from georeg.jobs.mission import Licence, MissionImage, licence_tag
from georeg.qa.pdf import _licence


def test_the_supplier_order_id_fills_only_a_gap() -> None:
    assert licence_tag(None, None) is None
    assert licence_tag(None, "SUP-1") == {"provider": None, "licence": None, "order_id": "SUP-1"}
    given = Licence(provider="Example Imaging", order_id="PO-7")
    assert licence_tag(given, "SUP-1") == {"provider": "Example Imaging", "licence": None,
                                           "order_id": "PO-7"}  # fmt: skip


@pytest.mark.parametrize("bad", ["", "a\nb", "x" * 201, "tab\there"])
def test_licence_fields_are_one_line(bad: str) -> None:
    with pytest.raises(pydantic.ValidationError):
        MissionImage.model_validate({"path": "inputs:a.tif", "licence": {"provider": bad}})


def test_the_report_shows_the_tag() -> None:
    assert _licence(None) == "not recorded"
    assert _licence({"provider": "Example Imaging", "licence": None, "order_id": "PO-7"}) == (
        "provider Example Imaging, order PO-7"
    )
