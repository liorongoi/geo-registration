"""A secret kept as the first line of a file an administrator wrote, perhaps on Windows."""

from __future__ import annotations

from pathlib import Path


def first_line(path: Path) -> str:
    """``path``'s first line, stripped ("" if none): UTF-8 with or without a byte-order
    mark (as Notepad saves it), or UTF-16 (as Windows PowerShell 5.1's ``>`` writes it)."""
    raw = path.read_bytes()
    text = (
        raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig")
    )
    lines = text.splitlines()
    return lines[0].strip() if lines else ""
