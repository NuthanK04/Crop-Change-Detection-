"""
preprocessing.py
----------------
Handles loading of the multi-band GeoTIFF, band metadata probing,
per-band normalization, and core spectral index computation.

Designed for a single stacked GeoTIFF containing both Kharif and
Rabi season bands (the files can hold any number of bands — the
band_cfg dict in feature_engineering.py maps names to indices).
"""

import sys
import numpy as np
import pandas as pd
import rasterio
from rasterio.errors import NotGeoreferencedWarning
import warnings
from pathlib import Path
from loguru import logger

warnings.filterwarnings("ignore", category=NotGeoreferencedWarning)

# ── Raster I/O ───────────────────────────────────────────────────────────────

def probe_raster(path: str | Path) -> dict:
    """
    Print and return metadata for every band in a GeoTIFF.
    Use this first to discover which bands map to which indices.

    Returns dict with keys: count, width, height, crs, dtypes,
    nodata, descriptions.
    """
    with rasterio.open(path) as src:
        info = {
            "count":        src.count,
            "width":        src.width,
            "height":       src.height,
            "crs":          str(src.crs),
            "dtypes":       src.dtypes,
            "nodata":       src.nodata,
            "descriptions": src.descriptions,
            "tags":         src.tags(),
        }
    logger.info(f"Raster: {Path(path).name}")
    logger.info(f"  Bands  : {info['count']}")
    logger.info(f"  Size   : {info['width']} × {info['height']}")
    logger.info(f"  CRS    : {info['crs']}")
    logger.info(f"  NoData : {info['nodata']}")
    for i, desc in enumerate(info["descriptions"], 1):
        logger.info(f"  Band {i:>2}: {desc}")
    return info


def load_raster(path: str | Path) -> tuple[np.ndarray, dict]:
    """
    Load all bands of a GeoTIFF.

    Returns:
        array   : float32 array [C, H, W]
        profile : rasterio profile dict (CRS, transform, etc.)
    """
    with rasterio.open(path) as src:
        array = src.read().astype(np.float32)
        profile = src.profile
    logger.info(f"Loaded {Path(path).name}  shape={array.shape}  dtype=float32")
    return array, profile


def load_raster_bands(
    path: str | Path,
    band_indices: list[int],
) -> np.ndarray:
    """
    Load only specified bands (1-indexed as rasterio uses).

    Returns float32 array [len(band_indices), H, W].
    """
    with rasterio.open(path) as src:
        array = src.read(band_indices).astype(np.float32)
    return array


def save_raster(
    array: np.ndarray,
    profile: dict,
    output_path: str | Path,
) -> None:
    """Save numpy array [C, H, W] (or [H, W]) as a GeoTIFF."""
    if array.ndim == 2:
        array = array[np.newaxis]
    profile = profile.copy()
    profile.update(count=array.shape[0], dtype=array.dtype)
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(output_path, "w", **profile) as dst:
        dst.write(array)
    logger.info(f"Saved raster → {output_path}")


# ── Spectral Index Helpers ────────────────────────────────────────────────────

def _safe_ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(a - b) / (a + b) with ε guard. Returns float32."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    return np.clip((a - b) / (a + b + 1e-8), -1, 1)


def compute_ndvi(image: np.ndarray, nir_idx: int, red_idx: int) -> np.ndarray:
    """NDVI = (NIR - Red) / (NIR + Red).  Returns [H, W] in [-1, 1]."""
    return _safe_ratio(image[nir_idx], image[red_idx])


def compute_ndwi(image: np.ndarray, green_idx: int, nir_idx: int) -> np.ndarray:
    """NDWI = (Green - NIR) / (Green + NIR).  Returns [H, W] in [-1, 1]."""
    return _safe_ratio(image[green_idx], image[nir_idx])


def compute_mndwi(image: np.ndarray, green_idx: int, swir1_idx: int) -> np.ndarray:
    """MNDWI = (Green - SWIR1) / (Green + SWIR1).  Returns [H, W] in [-1, 1]."""
    return _safe_ratio(image[green_idx], image[swir1_idx])


def compute_evi(
    image: np.ndarray,
    nir_idx: int,
    red_idx: int,
    blue_idx: int,
    G: float = 2.5,
    C1: float = 6.0,
    C2: float = 7.5,
    L: float = 1.0,
) -> np.ndarray:
    """
    EVI = G * (NIR - Red) / (NIR + C1*Red - C2*Blue + L).
    Returns [H, W] clipped to [-1, 1].
    """
    nir  = image[nir_idx].astype(np.float32)
    red  = image[red_idx].astype(np.float32)
    blue = image[blue_idx].astype(np.float32)
    evi  = G * (nir - red) / (nir + C1 * red - C2 * blue + L + 1e-8)
    return np.clip(evi, -1, 1)


def compute_savi(
    image: np.ndarray,
    nir_idx: int,
    red_idx: int,
    L: float = 0.5,
) -> np.ndarray:
    """
    SAVI = (NIR - Red) / (NIR + Red + L) * (1 + L).
    L=0.5 is standard for intermediate veg cover. Returns [H, W] in [-1, 1].
    """
    nir = image[nir_idx].astype(np.float32)
    red = image[red_idx].astype(np.float32)
    savi = (nir - red) / (nir + red + L + 1e-8) * (1 + L)
    return np.clip(savi, -1, 1)


def compute_bsi(
    image: np.ndarray,
    swir1_idx: int,
    red_idx: int,
    nir_idx: int,
    blue_idx: int,
) -> np.ndarray:
    """
    BSI (Bare Soil Index) = ((SWIR1 + Red) - (NIR + Blue)) /
                            ((SWIR1 + Red) + (NIR + Blue)).
    Returns [H, W] in [-1, 1].
    """
    swir1 = image[swir1_idx].astype(np.float32)
    red   = image[red_idx].astype(np.float32)
    nir   = image[nir_idx].astype(np.float32)
    blue  = image[blue_idx].astype(np.float32)
    num = (swir1 + red) - (nir + blue)
    den = (swir1 + red) + (nir + blue) + 1e-8
    return np.clip(num / den, -1, 1)


def compute_rvi(image: np.ndarray, nir_idx: int, red_idx: int) -> np.ndarray:
    """
    RVI (Ratio Vegetation Index) = NIR / Red.
    Clipped to [0, 30] and normalized to [0, 1].
    """
    nir = image[nir_idx].astype(np.float32)
    red = image[red_idx].astype(np.float32)
    rvi = nir / (red + 1e-8)
    return np.clip(rvi, 0, 30) / 30.0


# ── Normalization ─────────────────────────────────────────────────────────────

def normalize(
    image: np.ndarray,
    method: str = "percentile",
    percentile: float = 2.0,
) -> np.ndarray:
    """
    Normalize array to [0, 1].

    Args:
        method: 'minmax' | 'percentile' | 'zscore'
    """
    image = image.astype(np.float32)
    if method == "minmax":
        mn, mx = image.min(), image.max()
        return (image - mn) / (mx - mn + 1e-8)
    elif method == "percentile":
        lo = np.percentile(image, percentile)
        hi = np.percentile(image, 100 - percentile)
        return np.clip((image - lo) / (hi - lo + 1e-8), 0, 1)
    elif method == "zscore":
        return (image - image.mean()) / (image.std() + 1e-8)
    else:
        raise ValueError(f"Unknown normalization: '{method}'")


# ── NoData Handling ───────────────────────────────────────────────────────────

def mask_nodata(array: np.ndarray, nodata_val: float | None) -> np.ndarray:
    """Replace nodata pixels with NaN across all bands."""
    if nodata_val is None:
        return array
    arr = array.copy()
    arr[arr == nodata_val] = np.nan
    return arr


def flatten_valid(
    *arrays: np.ndarray,
    nodata_val: float | None = None,
) -> list[np.ndarray]:
    """
    Flatten [H, W] arrays and drop pixels where ANY band is NaN/nodata.

    Returns list of 1-D arrays (one per input), all same length.
    """
    flat = [a.ravel().astype(np.float32) for a in arrays]
    if nodata_val is not None:
        mask = np.ones(flat[0].shape, dtype=bool)
        for f in flat:
            mask &= (f != nodata_val) & np.isfinite(f)
        flat = [f[mask] for f in flat]
    return flat


if __name__ == "__main__":
    import sys
    path = r"data/raw/chikmagalur_dataset_final.tif"
    probe_raster(path)
