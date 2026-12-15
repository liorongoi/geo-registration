"""Sensor metadata from vendor sidecar files, through GDAL's metadata readers.

The sidecars below follow the vendors' formats (WorldView ``.IMD``; Pléiades Neo DIMAP
V2) with made-up values: the repository holds no vendor data.
"""

from __future__ import annotations

import warnings
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.enums import ColorInterp
from rasterio.errors import NotGeoreferencedWarning
from rasterio.transform import from_origin

from georeg.parsers.metadata import (
    SensorMetadata,
    UnknownBandsError,
    _float,
    band_choices,
    image_band,
    parse_band,
    read_metadata,
)

IMD = """version = "28.4";
generationTime = 2020-01-01T00:00:00.000000Z;
productOrderId = "000000000010_01_P001";
productCatalogId = "000000000000";
imageDescriptor = "ORStandard2A";
bandId = "BGRN";
panSharpenAlgorithm = "None";
numRows = 100;
numColumns = 100;
productLevel = "LV2A";
BEGIN_GROUP = IMAGE_1
	satId = "WV03";
	CatId = "104001000000";
	firstLineTime = 2020-01-01T08:30:00.123456Z;
	meanSunAz = 150.0;
	meanSunEl = 40.5;
	meanSatAz = 200.0;
	meanSatEl = 65.0;
	meanInTrackViewAngle = 10.0;
	meanCrossTrackViewAngle = -15.0;
	meanOffNadirViewAngle = 22.4;
	meanCollectedGSD = 0.35;
	cloudCover = 0.05;
END_GROUP = IMAGE_1
END;
"""

DIMAP = """<?xml version="1.0" encoding="UTF-8"?>
<Dimap_Document>
  <Dataset_Sources>
    <Source_Identification>
      <Strip_Source>
        <MISSION>PNEO</MISSION>
        <MISSION_INDEX>3</MISSION_INDEX>
        <IMAGING_DATE>2023-01-01</IMAGING_DATE>
        <IMAGING_TIME>10:30:12.3Z</IMAGING_TIME>
      </Strip_Source>
    </Source_Identification>
  </Dataset_Sources>
  <Geometric_Data>
    <Use_Area>
      <Located_Geometric_Values>
        <LOCATION_TYPE>Top Center</LOCATION_TYPE>
        <Acquisition_Angles><VIEWING_ANGLE unit="deg">10.0</VIEWING_ANGLE>
        <INCIDENCE_ANGLE unit="deg">11.0</INCIDENCE_ANGLE>
        </Acquisition_Angles>
      </Located_Geometric_Values>
      <Located_Geometric_Values>
        <LOCATION_TYPE>Center</LOCATION_TYPE>
        <Acquisition_Angles><AZIMUTH_ANGLE unit="deg">179.9</AZIMUTH_ANGLE>
        <VIEWING_ANGLE_ACROSS_TRACK unit="deg">12.0</VIEWING_ANGLE_ACROSS_TRACK>
        <VIEWING_ANGLE_ALONG_TRACK unit="deg">-1.0</VIEWING_ANGLE_ALONG_TRACK>
        <VIEWING_ANGLE unit="deg">12.04</VIEWING_ANGLE>
        <INCIDENCE_ANGLE_ALONG_TRACK>-1.1</INCIDENCE_ANGLE_ALONG_TRACK>
        <INCIDENCE_ANGLE_ACROSS_TRACK>13.1</INCIDENCE_ANGLE_ACROSS_TRACK>
        <INCIDENCE_ANGLE>13.2</INCIDENCE_ANGLE>
        </Acquisition_Angles>
        <Solar_Incidences><SUN_AZIMUTH unit="deg">160.0</SUN_AZIMUTH>
        <SUN_ELEVATION unit="deg">35.5</SUN_ELEVATION>
        </Solar_Incidences>
        <Ground_Sample_Distance><GSD_ACROSS_TRACK unit="m">0.32</GSD_ACROSS_TRACK>
        <GSD_ALONG_TRACK unit="m">0.30</GSD_ALONG_TRACK>
        </Ground_Sample_Distance>
      </Located_Geometric_Values>
    </Use_Area>
  </Geometric_Data>
</Dimap_Document>
"""

PNEO = "PNEO3_202301011030123_PMS-FS_ORT_PWOI_000001_1_1_F_1"


def _image(path: Path, count: int, colours: tuple[ColorInterp, ...] | None = None) -> Path:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path, "w", driver="GTiff", width=8, height=8, count=count,
                           dtype="uint16") as dst:  # fmt: skip
            dst.write(np.zeros((count, 8, 8), np.uint16))
            if colours is not None:
                dst.colorinterp = colours
    return path


def _read(path: Path) -> SensorMetadata:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(path) as src:
            return read_metadata(src)


def test_worldview(tmp_path: Path) -> None:
    img = _image(tmp_path / "x.tif", 4)
    (tmp_path / "x.IMD").write_text(IMD)
    m = _read(img)
    assert m.satellite == "WV03"
    assert m.acquired == datetime(2020, 1, 1, 8, 30, tzinfo=UTC)
    assert (m.off_nadir_deg, m.incidence_deg) == (22.4, 25.0)
    assert (m.sun_elevation_deg, m.gsd_m) == (40.5, 0.35)
    assert m.bands == ("B", "G", "R", "N")
    assert image_band(4, m) == (3, 2, 1)
    assert m.order_id == "000000000010_01_P001"


@pytest.mark.parametrize(
    ("band_id", "count", "bands", "chosen"),
    [
        ("P", 1, ("P",), 1),
        ("RGB", 3, ("R", "G", "B"), (1, 2, 3)),
        ("Multi", 8, ("C", "B", "G", "Y", "R", "RE", "N", "N2"), (5, 3, 2)),
        ("Multi", 4, ("B", "G", "R", "N"), (3, 2, 1)),
        ("BGRN", 3, None, None),  # the file does not match its bandId: not trusted
    ],
)
def test_worldview_bands(
    tmp_path: Path, band_id: str, count: int, bands: tuple[str, ...] | None, chosen: object
) -> None:
    img = _image(tmp_path / "x.tif", count)
    (tmp_path / "x.IMD").write_text(IMD.replace('"BGRN"', f'"{band_id}"'))
    m = _read(img)
    assert m.bands == bands
    if chosen is None:
        with pytest.raises(ValueError, match="--bands"):
            image_band(count, m)
    else:
        assert image_band(count, m) == chosen


def test_pleiades_neo(tmp_path: Path) -> None:
    img = _image(tmp_path / f"IMG_{PNEO}_RGB_R1C1.TIF", 3)
    (tmp_path / f"DIM_{PNEO}.XML").write_text(DIMAP)
    m = _read(img)
    assert m.satellite == "PNEO 3"
    assert m.acquired == datetime(2023, 1, 1, 10, 30, 12, tzinfo=UTC)
    # The scene centre's values, not the other located values.
    assert (m.off_nadir_deg, m.incidence_deg, m.sun_elevation_deg) == (12.04, 13.2, 35.5)
    assert m.gsd_m == pytest.approx((0.32 * 0.30) ** 0.5)
    assert m.bands is None  # no Band_Display_Order: the file's colours or --bands


PHR = "PHR1B_MS_202001011030000_SEN_0000000001-2"
#: Pléiades spectral ranges, nanometres (made-up values near the published ones).
P, B0, B1, B2, B3 = (("P", 470, 830), ("B0", 430, 550), ("B1", 490, 610), ("B2", 600, 720),
                     ("B3", 750, 950))  # fmt: skip
MS = (B0, B1, B2, B3)


def _phr(folder: Path, bands: tuple[tuple[str, float, float], ...] = MS) -> Path:
    """A Pléiades primary product GDAL's DIMAP driver opens: one image of ``bands`` (ID
    and spectral range in nanometres, in file order) and its DIM_*.XML."""
    count = len(bands)
    _image(folder / f"IMG_{PHR}_R1C1.TIF", count)
    ranges = "".join(
        f"<Band_Spectral_Range><BAND_ID>{i}</BAND_ID><MEASURE_UNIT>nanometer</MEASURE_UNIT>"
        f"<MIN>{lo}</MIN><MAX>{hi}</MAX></Band_Spectral_Range>"
        for i, lo, hi in bands
    )
    raster = f"""<Raster_Data><Data_Access><DATA_FILE_FORMAT>image/tiff</DATA_FILE_FORMAT>
      <Data_Files><Data_File tile_R="1" tile_C="1">
      <DATA_FILE_PATH href="IMG_{PHR}_R1C1.TIF"/></Data_File></Data_Files></Data_Access>
      <Raster_Dimensions><NROWS>8</NROWS><NCOLS>8</NCOLS><NBANDS>{count}</NBANDS>
      </Raster_Dimensions><Raster_Display><Band_Display_Order>
      <RED_CHANNEL>B2</RED_CHANNEL><GREEN_CHANNEL>B1</GREEN_CHANNEL>
      <BLUE_CHANNEL>B0</BLUE_CHANNEL></Band_Display_Order></Raster_Display></Raster_Data>
      <Radiometric_Data><Radiometric_Calibration><Instrument_Calibration>
      <Band_Measurement_List>{ranges}</Band_Measurement_List>
      </Instrument_Calibration></Radiometric_Calibration></Radiometric_Data>"""
    doc = (
        DIMAP.replace("<Dataset_Sources>", '<Metadata_Identification><METADATA_FORMAT '
                      'version="2.0">DIMAP</METADATA_FORMAT></Metadata_Identification>'
                      "<Dataset_Sources>")
        .replace(">PNEO<", ">PHR<").replace(">3<", ">1B<")
        .replace("</Dimap_Document>", f"{raster}</Dimap_Document>")
    )  # fmt: skip
    dim = folder / f"DIM_{PHR}.XML"
    dim.write_text(doc)
    return dim


def test_pleiades_through_its_dimap(tmp_path: Path) -> None:
    # Opened by its DIM_*.XML (GDAL's DIMAP driver) or by its image, the same metadata.
    dim = _phr(tmp_path)
    for path in (dim, tmp_path / f"IMG_{PHR}_R1C1.TIF"):
        m = _read(path)
        assert m.satellite == "PHR 1B"
        assert (m.off_nadir_deg, m.incidence_deg, m.sun_elevation_deg) == (12.04, 13.2, 35.5)
        assert m.bands == ("B", "G", "R", "N")
        assert image_band(4, m) == (3, 2, 1)


@pytest.mark.parametrize(
    ("bands", "colours"),
    [
        ((P,), ("P",)),
        ((B2, B1, B0), ("R", "G", "B")),  # natural colour, stored red first
        ((B3, B2, B1), ("N", "R", "G")),  # false colour: no blue, so --bands
        (  # Pléiades Neo
            (
                ("R", 620, 690),
                ("G", 490, 610),
                ("B", 450, 520),
                ("NIR", 765, 880),
                ("RE", 700, 750),
                ("DB", 400, 450),
            ),
            ("R", "G", "B", "N", "RE", "C"),
        ),
        ((B0,), None),  # one band that is not panchromatic
    ],
)
def test_dimap_band_colours(
    tmp_path: Path,
    bands: tuple[tuple[str, float, float], ...],
    colours: tuple[str, ...] | None,
) -> None:
    assert _read(_phr(tmp_path, bands)).bands == colours


def test_dimap_band_list_must_fit_the_file(tmp_path: Path) -> None:
    _phr(tmp_path)
    _image(tmp_path / f"IMG_{PHR}_R1C1.TIF", 3)  # the DIMAP lists 4 bands
    assert _read(tmp_path / f"IMG_{PHR}_R1C1.TIF").bands is None


def test_dimap_band_without_a_range(tmp_path: Path) -> None:
    dim = _phr(tmp_path)
    dim.write_text(dim.read_text().replace("<MAX>720</MAX>", ""))
    assert _read(dim).bands is None


def test_dimap_with_an_unreadable_image(tmp_path: Path) -> None:
    dim = _phr(tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(dim) as src:
            (tmp_path / f"IMG_{PHR}_R1C1.TIF").write_bytes(b"not an image")
            with pytest.raises(rasterio.errors.RasterioIOError):
                read_metadata(src)


def test_pan_and_near_infrared_colours(tmp_path: Path) -> None:
    pan = (ColorInterp.pan,)
    assert _read(_image(tmp_path / "p.tif", 1, pan)).bands is None  # one band: band 1
    colours = (ColorInterp.red, ColorInterp.green, ColorInterp.blue, ColorInterp.nir)
    m = _read(_image(tmp_path / "rgbn.tif", 4, colours))
    assert m.bands == ("R", "G", "B", "N")
    assert image_band(4, m) == (1, 2, 3)


def test_pleiades_without_a_centre(tmp_path: Path) -> None:
    img = _image(tmp_path / f"IMG_{PNEO}_RGB_R1C1.TIF", 3)
    (tmp_path / f"DIM_{PNEO}.XML").write_text(DIMAP.replace(">Center<", ">Bottom Center<"))
    m = _read(img)
    assert m.satellite == "PNEO 3"
    assert m.off_nadir_deg is None


def test_colour_interpretation_and_plain_files(tmp_path: Path) -> None:
    rgb = (ColorInterp.blue, ColorInterp.green, ColorInterp.red, ColorInterp.undefined)
    m = _read(_image(tmp_path / "bgr.tif", 4, rgb))
    assert m.bands == ("B", "G", "R", "?")
    assert image_band(4, m) == (3, 2, 1)
    plain = _read(_image(tmp_path / "plain.tif", 1))
    assert plain == SensorMetadata(bands=None)
    assert image_band(1, plain) == 1


def test_image_band_override_and_errors() -> None:
    m = SensorMetadata()
    assert image_band(4, m, 2) == 2
    assert image_band(4, m, (3, 2, 1)) == (3, 2, 1)
    with pytest.raises(ValueError, match="--bands"):
        image_band(4, m)
    with pytest.raises(ValueError, match="not in an image of 4 bands"):
        image_band(4, m, (5, 2, 1))
    # Known colours without a panchromatic band or all of red, green and blue.
    with pytest.raises(ValueError, match="--bands"):
        image_band(3, SensorMetadata(bands=("N", "R", "G")))


def test_unknown_colours_offer_the_usual_choices() -> None:
    with pytest.raises(UnknownBandsError) as err:
        image_band(4, SensorMetadata())
    assert err.value.count == 4
    assert band_choices(4, 20) == (("3,2,1", "1,2,3", "1", "2", "3", "4"), "3,2,1")
    assert band_choices(8, 20)[0][:3] == ("5,3,2", "1,2,3", "3,2,1")
    assert band_choices(3, 20) == (("1,2,3", "3,2,1", "1", "2", "3"), "1,2,3")
    assert band_choices(2, 20) == (("1", "2"), "1")
    many = band_choices(40, 20)[0]
    assert len(many) == 20  # a question holds at most 20 options
    for option in many:
        image_band(40, SensorMetadata(), parse_band(option))  # every option is usable


@pytest.mark.parametrize(("text", "band"), [("1", 1), ("3,2,1", (3, 2, 1))])
def test_bands_are_parsed(text: str, band: object) -> None:
    assert parse_band(text) == band


@pytest.mark.parametrize("bad", ["", "a", "1,2", "0", "1,2,0"])
def test_bad_bands_are_refused(bad: str) -> None:
    with pytest.raises(ValueError, match="band"):
        parse_band(bad)


def test_unreadable_values_are_unknown(tmp_path: Path) -> None:
    assert _float(None) is None
    assert _float("n/a") is None
    assert _float("inf") is None
    assert _float(' "12.5" ') == 12.5
    img = _image(tmp_path / "bad_time.tif", 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(img, "r+") as dst:
            dst.update_tags(ns="IMAGERY", ACQUISITIONDATETIME="yesterday", SATELLITEID="X")
    m = _read(img)
    assert (m.satellite, m.acquired) == ("X", None)


def test_worldview_band_mismatch_falls_back_to_the_files_colours(tmp_path: Path) -> None:
    """An IMD band order that does not fit the file leaves the file's own colours."""
    img = tmp_path / "x.tif"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open(img, "w", driver="GTiff", width=8, height=8, count=3,
                           dtype="uint8", photometric="RGB") as dst:  # fmt: skip
            dst.write(np.zeros((3, 8, 8), np.uint8))
    (tmp_path / "x.IMD").write_text(IMD)  # BGRN: four bands
    m = _read(img)
    assert m.satellite == "WV03"
    assert m.bands == ("R", "G", "B")
    assert image_band(3, m) == (1, 2, 3)


def test_grey_band_with_alpha(tmp_path: Path) -> None:
    m = _read(_image(tmp_path / "ga.tif", 2, (ColorInterp.gray, ColorInterp.alpha)))
    assert m.bands == ("P", "A")
    assert image_band(2, m) == 1
    # A lone grey first band is GDAL's default for any multi-band file: not trusted.
    m = _read(_image(tmp_path / "gu.tif", 2, (ColorInterp.gray, ColorInterp.undefined)))
    assert m.bands is None


def test_unreadable_rpc_sidecar(tmp_path: Path) -> None:
    """A vendor _RPC.TXT that GDAL cannot read does not stop the metadata read."""
    img = tmp_path / "scene.tif"
    t = from_origin(35.0, 32.0, 1e-4, 1e-4)
    with rasterio.open(img, "w", driver="GTiff", width=8, height=8, count=1, dtype="uint8",
                       crs="EPSG:4326", transform=t) as dst:  # fmt: skip
        dst.write(np.zeros((1, 8, 8), np.uint8))
    (tmp_path / "scene_RPC.TXT").write_bytes(b"\x00\x01LINE_OFFSET 12\nfoo: bar\n")
    with rasterio.open(img) as src:
        meta = read_metadata(src)
        assert meta.bands is None
        assert image_band(src.count, meta) == 1


#: A Cartosat-1 *_MET.TXT, shortened: the lines the reader uses and their neighbours.
CARTOSAT_MET = """ProductID=221886521
SatID=CARTOSAT-1
Sensor=PAN_FORE
DateOfPass=30NOV14
PassType=PLD
SunAzimuth=160.45833327
SunElevation=36.63626047
SatelliteHeading=192.42126200
AngleIncidence=28.94782225
DEMCorrection=NONE
"""


def test_cartosat_met(tmp_path: Path) -> None:
    img = _image(tmp_path / "221886521_F_BAND.tif", 1)
    (tmp_path / "221886521_F_MET.TXT").write_text(CARTOSAT_MET)
    (tmp_path / "221886521_A_MET.TXT").write_text(CARTOSAT_MET.replace("28.94", "5.69"))
    m = _read(img)
    assert (m.satellite, m.acquired) == ("CARTOSAT-1", datetime(2014, 11, 30, tzinfo=UTC))
    assert (m.incidence_deg, m.sun_elevation_deg) == (28.94782225, 36.63626047)
    assert m.off_nadir_deg is None
    # An image whose name says nothing takes the only MET file in its folder.
    other = tmp_path / "solo"
    other.mkdir()
    (other / "x_MET.txt").write_text(CARTOSAT_MET.replace("30NOV14", "bad"))
    m = _read(_image(other / "BAND.tif", 1))
    assert (m.incidence_deg, m.acquired) == (28.94782225, None)
    # Two that do not match the name: unknown, not a guess.
    (other / "y_MET.TXT").write_text(CARTOSAT_MET)
    assert _read(other / "BAND.tif") == SensorMetadata()


def test_met_lookup_needs_a_real_folder(tmp_path: Path) -> None:
    """An in-memory image has no folder to look in; an unreadable MET file is no MET."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", NotGeoreferencedWarning)
        with rasterio.open("/vsimem/georeg-test/m.tif", "w", driver="GTiff", width=8,
                           height=8, count=1, dtype="uint8") as dst:  # fmt: skip
            dst.write(np.zeros((1, 8, 8), np.uint8))
        with rasterio.open("/vsimem/georeg-test/m.tif") as src:
            assert read_metadata(src) == SensorMetadata()
    (tmp_path / "x_MET.TXT").mkdir()
    assert _read(_image(tmp_path / "x.tif", 1)) == SensorMetadata()
