# Development benchmark data

Phase 0 of the plan builds a development benchmark from public imagery. Lior's in-house
images are used only inside Lior's network, for the final accuracy gate.

## Rules

- The repository is public: data files are never committed. A manifest in
  `benchmarks/datasets/` lists each file's https URL, role, licence, source, size and
  SHA-256.
- A manifest is a draft until frozen. `georeg-data freeze` downloads everything, records the
  checksums and sets `frozen = true` with a new version. A frozen manifest is only changed by
  bumping its version, so every benchmark result names exactly the data it ran on.
- Only data whose licence allows this use is listed.

## devbench 0.1.0 (draft)

WorldView-3 Level-1B panchromatic images over San Fernando, Buenos Aires, from the IARPA
Multi-View Stereo 3D Mapping benchmark (Johns Hopkins APL), hosted in the public SpaceNet
bucket on AWS. Distribution statement: "Approved for public release; distribution is
unlimited". Imagery courtesy of DigitalGlobe (now Vantor). Cite: *A Multiple View Stereo
Benchmark for Satellite Imagery*, IEEE AIPR 2016.

| What | Count | Size |
|---|---|---|
| WorldView-3 PAN NITF with embedded RPC00B (27648 x 29696, 0.3 m, JPEG 2000) | 8 dates, Nov 2014 to Dec 2015 | about 6.4 GB |
| Vendor metadata tarballs (IMD, RPB, ATT, EPH) | 8 | 25 MB |
| Airborne lidar DSM ground truth, UTM 21S, 0.3 m | 4 sites | 96 MB |
| AOI polygons (KML) of those sites | 4 | 3 KB |

The full set has 50 dates (41 GB); more are added when the matcher work needs them.

### Open items

1. **Reference orthophoto.** The set has no orthophoto. Candidate: build one from the lidar
   DSM and a well-registered image, with independent check points from the lidar. To be
   decided at the start of Phase 1.
2. **Pléiades Neo.** ESA's third-party-missions page lists a Pléiades Neo Primary sample
   (La Crau, France, 2 GB) with Ortho samples of the same area; download may need a free ESA
   EO sign-in.
3. **EROS C.** No public Level-1 sample found yet.

## Extra sensors (drafts, added 2026-12-09)

Lior chose to add these for sensor variety. Neither source could be reached from the cloud
sandbox, so the first download and the RPC check run on the benchmark Mac.

| Manifest | Sensor | Source | Terms |
|---|---|---|---|
| `cartosat-samples.toml` | Cartosat-3 PAN and MX, Cartosat-1 stereo | ISRO NRSC Bhoonidhi sample products | Public samples; no licence terms stated |
| `zy3-whu-tlc.toml` | ZY-3 three-line camera, refined RPCs, 5 m DSM | WHU-TLC (Wuhan University) | Public research dataset; cite ICCV 2021 paper |

Searched and not used: Pléiades (only ESA's La Crau sample, "all rights reserved"), Satellogic
(no RPCs, licence forbids sharing results), SPOT World Heritage (non-commercial, excludes
benchmarking), DFC2019 (WorldView-3 again, IEEE account needed).

### Cartosat check (benchmark Mac, 2026-12-09)

`cartosat-samples` is frozen at 1.0.0 (5.5 GB). Every product has a usable RPC:

| Product | Size | RPC |
|---|---|---|
| Cartosat-3 PAN, 0.28 m | 72441 x 75258, 1 band | `BAND_RPC.txt`, read by GDAL as is |
| Cartosat-3 MX, 1.1 m | 4 bands of 18340 x 18767 | one `BAND_RPC.txt` shared by `BAND1..4.tif` |
| Cartosat-1 stereo, 2.5 m (two pairs) | 12000 x 12000 per view (A, F) | `*_RPC_ORG.TXT` is plain text; `*_RPC.TXT` is vendor-encoded |

RPC and the products' own georeferencing agree within about 30 m (Cartosat-3) and 800 m
(Cartosat-1 ortho-kit), as expected before registration. Phase 1's RPC loader must find
`*_RPC_ORG.TXT` and a shared `BAND_RPC.txt`. The archives carry no licence or readme.

### ZY-3 check (benchmark Mac, 2026-12-09)

`zy3-whu-tlc` is frozen at 1.0.0: one 11.1 GB RAR 5 archive (30.7 GB unpacked, 2,599 entries).
The download needed 7 resumes from a slow server, which led to the automatic retries in
`georeg-data fetch`.

| Split | Scenes | Images | RPC | DSM |
|---|---:|---:|---|---|
| train | 127 | 381 views of 5120 x 5120, uint16 | `0000/0001/0002.rpc` beside each `.tif`, read by GDAL as is | one 5 m float32 `ground_truth.tif` per scene, `.tfw`, no CRS |
| test | 46 | 138 | same | same |

**The geolocation is synthetic.** The authors moved every scene to a made-up place (the
sample scene sits near 30 N, 135 W, in the Pacific), keeping images, RPCs and DSM consistent
with each other. ZY-3 therefore tests RPC maths, multi-view matching and checks against its
own DSM, but not registration to real-world references; Cartosat covers that. The archive
carries no licence or readme.

## Height references (`heights.toml`)

RPCs take heights above the WGS 84 ellipsoid. Copernicus DEM GLO-30 gives heights above
the EGM2008 geoid, so `georeg.geometry.height.HeightService` adds the EGM2008 undulation
(PROJ's `us_nga_egm08_25.tif`) to every DEM post once, then answers each query with one
bilinear lookup.

| Item | Status |
|---|---|
| GLO-30 tile S35 W059 (Buenos Aires devbench sites) | checksummed in the sandbox, 39 MB |
| EGM2008 2.5' grid | checksummed on the benchmark Mac, 81 MB; undulation at the Buenos Aires sites about +16 m |

Cartosat tiles join once the Cartosat scene footprints are read from their RPCs.
