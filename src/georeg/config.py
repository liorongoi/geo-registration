"""The site's configuration: the defaults an administrator sets for every mission.

A TOML file given to ``georeg serve --config``. The coordinator applies it when a mission
is submitted, so the mission in the queue carries every value it runs with and every
worker sees the same ones; a mission's own value wins over the site's (Lior, 12 Dec: "let
me also choose that in the configuration of the system"). Example::

    [ortho_export]
    outside = "nodata"   # pixels outside the image: "mask" (the default) or "nodata"
    nodata = 0           # the value they get with "nodata"
"""

from __future__ import annotations

import tomllib
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

#: How an orthophoto marks the pixels the image does not cover: a mask (no pixel value is
#: given up) or a no-data value, which some tools expect.
Outside = Literal["mask", "nodata"]
NoData = Annotated[float, Field(allow_inf_nan=False)]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class OrthoDefaults(_Section):
    outside: Outside = "mask"
    nodata: NoData = 0.0


class SiteConfig(_Section):
    ortho_export: OrthoDefaults = OrthoDefaults()

    @classmethod
    def load(cls, path: Path) -> SiteConfig:
        """The configuration in the TOML file ``path``; ValueError if it is not valid."""
        try:
            with path.open("rb") as f:
                return cls.model_validate(tomllib.load(f))
        except tomllib.TOMLDecodeError as exc:
            raise ValueError(f"{path.name}: {exc}") from exc
