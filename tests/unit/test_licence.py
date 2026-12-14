"""Licence tags (SRS FR-SRC-004): recorded and shown, never enforced."""

from __future__ import annotations

import pydantic
import pytest

from georeg.jobs.mission import Licence, MissionImage, licence_tag
from georeg.qa.pdf import _licence


def test_the_supplier_files_fill_only_a_gap() -> None:
    assert licence_tag(None, {}) is None
    supplier = {"order_id": "SUP-1", "licence": "archive", "satellite": "WV03"}
    assert licence_tag(None, supplier) == {"provider": None, "licence": "archive",
                                           "order_id": "SUP-1"}  # fmt: skip
    given = Licence(provider="Example Imaging", order_id="PO-7")
    assert licence_tag(given, supplier) == {"provider": "Example Imaging", "licence": "archive",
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


def test_a_supplier_field_that_is_not_one_line_is_left_out() -> None:
    supplier = {"provider": "Bad\nName", "licence": "x" * 201, "order_id": 7}
    assert licence_tag(None, supplier) is None
