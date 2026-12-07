"""
Train on HSC x Legacy data served by survey2zarray instead of the neighbours HDF5 file.

Modules: coadds (download the coadds), fits_tiles (HF cutouts -> FITS), catalogue (split,
exclusions, neighbours), build_stores (survey and dataset stores), dataset (S2ZNeighboursDataset),
check_store (compare with the HDF5 pipeline). Needs survey2zarray (Python >= 3.13).
"""

# Bands in model order (HSC y is read but dropped, as in NeighborsDataset)
SURVEY_BANDS = {"hsc": ("g", "r", "i", "z", "y"), "legacy": ("g", "r", "i", "z")}
HF_BANDS = {"hsc": ("hsc-g", "hsc-r", "hsc-i", "hsc-z", "hsc-y"), "legacy": ("des-g", "des-r", "des-i", "des-z")}
HF_IMAGE_COLUMN = {"hsc": "hsc_image", "legacy": "legacysurvey_image"}

PIXEL_SCALE_ARCSEC = {"hsc": 0.168, "legacy": 0.262}
TILE_PIXELS = 160  # HF cutout size
ZEROPOINT = {"hsc": 27.0, "legacy": 22.5}
TELESCOPE = {"hsc": "Subaru", "legacy": "CTIO-4m"}
INSTRUMENT = {"hsc": "HSC", "legacy": "DECam"}

# 76 HSC px, 48 Legacy px: both even, so the served grid lands on stored pixel centres
CUTOUT_ARCSEC = 12.7
MARGIN_PX = 2


def store_name(survey: str, band: str) -> str:
    return f"{survey}_{band}"


def survey_store_names(survey: str) -> list[str]:
    return [store_name(survey, band) for band in SURVEY_BANDS[survey]]


def served_pixels(survey: str, cutout_arcsec: float = CUTOUT_ARCSEC) -> int:
    return max(1, int(round(cutout_arcsec / PIXEL_SCALE_ARCSEC[survey])))
