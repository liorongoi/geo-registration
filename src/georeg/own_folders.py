"""The storage roots of georeg on one person's own PC (ADR 0020): added by picking files and
folders in the system's own window, kept in a file, and used at once.

A site's storage roots are its administrator's (``--root``). On one's own PC there is no
administrator to ask, so ``georeg serve --own-folders FILE`` lets the web app open the
system's file window on this PC's screen. What is picked there, and only that, becomes a
storage root: the page never sees or lists any other folder, and it cannot name one.

Run as a module, this is the window itself: ``python -m georeg.own_folders <what> <start>``
prints what was picked as a JSON list. It is a process of its own because Tk wants its
process's main thread.
"""

from __future__ import annotations

import contextlib
import json
import re
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Final, Literal, cast, get_args

from georeg.jobs.storage import StorageError, StorageRoots, normalize
from georeg.qa.report import atomic_write

#: What the window picks: image files, one orthophoto, height files, one geoid grid, one
#: control point file, one QA file, a folder to look in, or a folder to write in.
What = Literal["images", "ortho", "dem", "geoid", "gcp", "qa", "folder", "output"]
#: Results go under a storage root, never at its top, where jobs' paths cannot point: in
#: this folder of one that is picked whole.
RESULTS: Final = "georeg-results"
#: How long the window may stay open, in seconds.
PICK_TIMEOUT_S: Final = 3600.0

_IMAGES: Final = "*.tif *.tiff *.ntf *.nitf *.jp2 *.j2k *.vrt"
_HEIGHTS: Final = "*.dt0 *.dt1 *.dt2 *.tif *.tiff *.vrt"
_TITLES: Final[dict[What, str]] = {
    "images": "Add images", "ortho": "Choose the orthophoto", "dem": "Choose the DEM tiles",
    "geoid": "Choose the geoid grid", "gcp": "Open a GCP file", "qa": "Open a run's QA file",
    "folder": "Add a folder to georeg", "output": "Choose the output folder"}  # fmt: skip
_TYPES: Final[dict[What, tuple[str, str]]] = {
    "images": ("Images", _IMAGES), "ortho": ("Images", _IMAGES), "dem": ("Heights", _HEIGHTS),
    "geoid": ("Geoid grids", "*.gtx *.tif *.tiff"), "gcp": ("Control points", "*.csv"),
    "qa": ("QA files", "*_qa.json")}  # fmt: skip
_MANY: Final = ("images", "dem")
_FOLDERS: Final = ("folder", "output")

Ask = Callable[[What, Path | None], list[Path]]


class PickError(Exception):
    """Nothing could be picked: why, in words for the user."""


class PickBusyError(PickError):
    """The window is open already."""


# ----------------------------------------------------------------------------- the file


def load_roots(file: Path) -> dict[str, str]:
    """The folders kept in ``file``, by storage root name; none when it is not there.
    Raises :class:`ValueError` when it cannot be read."""
    if not file.exists():
        return {}
    try:
        roots = json.loads(file.read_text(encoding="utf-8")).get("roots", {})
        StorageRoots(roots)  # its rules: names, absolute folders
        return {str(name): str(folder) for name, folder in roots.items()}
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        raise ValueError(f"{file} cannot be read ({exc}); delete it and choose your folders "
                         "again") from exc  # fmt: skip


def save_roots(file: Path, roots: dict[str, str]) -> None:
    """Keeps ``roots`` in ``file``, beside whatever else it holds."""
    StorageRoots(roots)
    save_setting(file, "roots", roots)


def save_setting(file: Path, name: str, value: object) -> None:
    """Keeps ``value`` in ``file``; :class:`ValueError` when what is there cannot be read,
    rather than losing it."""
    kept: dict[str, object] = {}
    if file.exists():
        load_roots(file)
        kept = json.loads(file.read_text(encoding="utf-8"))
    text = json.dumps({**kept, name: value}, indent=1, ensure_ascii=False)
    atomic_write(file, lambda p: p.write_text(text, encoding="utf-8"))


def root_name(folder: Path, taken: Iterable[str]) -> str:
    """A storage root name for ``folder``: its own name in lower-case letters, digits and
    dashes (``folder`` when that leaves nothing), numbered when it is taken."""
    base = re.sub(r"[^a-z0-9]+", "-", folder.name.lower()).strip("-")
    base = re.sub(r"^[^a-z]+", "", base)[:28] or "folder"
    used, name, n = set(taken), base, 2
    while name in used:
        name, n = f"{base}-{n}", n + 1
    return name


# -------------------------------------------------------------------------- the picking


class OwnFolders:
    """Lets the user pick on this PC's screen, and adds what holds it to ``roots`` (shared
    with this process's workers) and to ``file`` (for the next start)."""

    def __init__(self, roots: StorageRoots, file: Path, ask: Ask | None = None) -> None:
        self.roots, self.file = roots, file
        self.ask: Ask = ask or ask_on_screen
        self._open = threading.Lock()

    def folders(self) -> dict[str, str]:
        """Each storage root's folder on this PC, for its own user to tell them apart."""
        return {name: str(self.roots.folder(name)) for name in self.roots.names}

    def pick(self, what: What, start: str | None = None) -> list[str]:
        """What the user picks, as stored paths; nothing when they cancel. For ``folder``,
        where to look: ``root:`` or ``root:a/b``. The window opens at ``start`` (stored)."""
        if not self._open.acquire(blocking=False):
            raise PickBusyError("the window to pick from is open already: look behind your browser")
        try:
            picked = self.ask(what, self._folder(start))
            if what in _FOLDERS:
                return [self._stored_folder(p, results=what == "output") for p in picked]
            return [self._stored_file(p) for p in picked]
        finally:
            self._open.release()

    def _folder(self, start: str | None) -> Path | None:
        """The folder ``start`` names, if it is there."""
        if start is None:
            return None
        root, _, rel = start.partition(":")
        try:
            folder = self.roots.resolve(start) if rel else self.roots.folder(root)
            return folder if folder.is_dir() else None
        except (StorageError, OSError):
            return None

    def _stored_file(self, path: Path) -> str:
        try:
            return self.roots.store(path)
        except StorageError:  # under no root yet: its folder becomes one
            normalize(f"new:{path.name}")  # a name georeg cannot keep adds no folder
            return normalize(f"{self._add(path.parent)}:{path.name}")

    def _stored_folder(self, folder: Path, *, results: bool) -> str:
        root = next((n for n in self.roots.names if self.roots.folder(n) == folder), None)
        if root is None:
            with contextlib.suppress(StorageError):
                return self.roots.store(folder)
            root = self._add(folder)
        if not results:
            return f"{root}:"
        (folder / RESULTS).mkdir(exist_ok=True)
        return f"{root}:{RESULTS}"

    def _add(self, folder: Path) -> str:
        """Makes ``folder`` a storage root, in the file first: the window that starts georeg
        may have changed it."""
        kept = load_roots(self.file)
        name = root_name(folder, {*kept, *self.roots.names})
        save_roots(self.file, kept | {name: str(folder)})
        self.roots.add(name, folder)
        return name


def ask_on_screen(what: What, start: Path | None) -> list[Path]:
    """Opens the system's file window in a process of its own and waits for the answer."""
    argv = [sys.executable, "-I", "-X", "utf8", "-m", "georeg.own_folders", what, str(start or "")]
    no_window = 0x08000000 if sys.platform == "win32" else 0  # no console behind it
    try:
        done = subprocess.run(argv, stdin=subprocess.DEVNULL, capture_output=True,  # noqa: S603
                              timeout=PICK_TIMEOUT_S, check=False, encoding="utf-8",
                              errors="replace", creationflags=no_window)  # fmt: skip
    except subprocess.TimeoutExpired:
        return []
    if done.returncode:
        why = (done.stderr.strip().splitlines() or ["no reason given"])[-1]
        raise PickError(f"the window to pick from did not open: {why}")
    return [Path(p) for p in json.loads(done.stdout)]


# --------------------------------------------------------------------------- the window


def show(what: What, start: str) -> list[str]:  # pragma: no cover (needs a screen: Windows CI)
    """The system's own window, above the browser that asked for it."""
    import tkinter as tk  # noqa: PLC0415
    from tkinter import filedialog  # noqa: PLC0415

    if sys.platform == "win32":
        import ctypes  # noqa: PLC0415

        with contextlib.suppress(AttributeError, OSError):  # sharp on a scaled screen
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
    root = tk.Tk()
    # Shown, but not to be seen: a window that was never shown keeps nothing above the browser.
    root.attributes("-alpha", 0.0)
    root.attributes("-topmost", True)
    root.geometry(f"1x1+{root.winfo_screenwidth() // 2}+{root.winfo_screenheight() // 3}")
    root.update()
    title, at = _TITLES[what], start or None
    if what in _FOLDERS:
        folder = filedialog.askdirectory(parent=root, title=title, initialdir=at,
                                         mustexist=True)  # fmt: skip
        return [folder] if folder else []
    types = [_TYPES[what], ("All files", "*")]
    if what in _MANY:
        return list(filedialog.askopenfilenames(parent=root, title=title, initialdir=at,
                                                filetypes=types) or ())  # fmt: skip
    file = filedialog.askopenfilename(parent=root, title=title, initialdir=at, filetypes=types)
    return [file] if file else []


def main(argv: Sequence[str]) -> int:
    what, start = argv
    if what not in get_args(What):
        raise SystemExit(f"cannot pick {what!r}")
    print(json.dumps(show(cast("What", what), start)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
