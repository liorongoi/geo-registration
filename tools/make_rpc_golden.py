"""Write tests/data/rpc_golden.json: GDAL's RPC results on the synthetic scene.

Run on Linux with the pinned rasterio (``uv run python tools/make_rpc_golden.py``). The
test in tests/unit/test_gdal_golden.py then checks that GDAL on every CI platform (Linux,
Windows, macOS) gives the same answers within 0.05 px.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.rpc import RPC
from rasterio.transform import RPCTransformer

from georeg.geometry.synthetic import ground_points, scene_model
from georeg.parsers.rpc import rpc_to_gdal_metadata

OUT = Path(__file__).resolve().parent.parent / "tests" / "data" / "rpc_golden.json"


def main() -> None:
    model = scene_model(seed=7, nonlinear=1e-3)
    lon, lat, h = ground_points(model, 300, seed=11)
    with RPCTransformer(RPC.from_gdal(rpc_to_gdal_metadata(model))) as t:
        rows, cols = t.rowcol(lon, lat, zs=h, op=lambda x: x)
        line, samp = np.asarray(rows) - 0.5, np.asarray(cols) - 0.5
        gx, gy = t.xy(line + 0.5, samp + 0.5, zs=h, offset="ul")
    data = {
        "gdal": rasterio.__gdal_version__,
        "rasterio": rasterio.__version__,
        "model": {"seed": 7, "nonlinear": 1e-3},
        "ground": {"lon": lon.tolist(), "lat": lat.tolist(), "h": h.tolist()},
        "forward": {"line": line.tolist(), "samp": samp.tolist()},
        "inverse": {"lon": np.asarray(gx).tolist(), "lat": np.asarray(gy).tolist()},
    }
    OUT.write_text(json.dumps(data, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
