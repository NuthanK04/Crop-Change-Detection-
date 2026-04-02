"""
feature_engineering.py
-----------------------
Extracts a rich 14-feature matrix per pixel from the stacked GeoTIFF.

BAND CONFIGURATION (edit BAND_CFG to match your raster's band order):
─────────────────────────────────────────────────────────────────────
The dataset is assumed to be a single stacked multi-temporal GeoTIFF
where Kharif and Rabi season bands are stored sequentially.

Default layout for Sentinel-2 derived stacked raster (common export):
  Kharif season bands (0-indexed):
    0 → Blue_K    1 → Green_K    2 → Red_K    3 → NIR_K
    4 → SWIR1_K   5 → SWIR2_K
  Rabi season bands:
    6 → Blue_R    7 → Green_R    8 → Red_R    9 → NIR_R
    10 → SWIR1_R  11 → SWIR2_R
  Optional:
    12 → Label/Mask band (if included in the raster)

Edit BAND_CFG below to match your actual raster. Run:
    python src/preprocessing.py
to print your raster's band descriptions and adjust accordingly.

FEATURES COMPUTED (14 features):
─────────────────────────────────
Vegetation indices:
  1.  NDVI_Kharif          — Vegetation health (Kharif)
  2.  NDVI_Rabi            — Vegetation health (Rabi)
  3.  NDVI_Change          — NDVI_Rabi - NDVI_Kharif
  4.  EVI_Kharif           — Enhanced Vegetation Index (Kharif)
  5.  EVI_Rabi             — Enhanced Vegetation Index (Rabi)
  6.  SAVI_Kharif          — Soil-Adjusted Vegetation Index (Kharif)
  7.  SAVI_Rabi            — Soil-Adjusted Vegetation Index (Rabi)
  8.  RVI_Kharif           — Ratio Vegetation Index (Kharif)

Water / moisture indices:
  9.  NDWI_Kharif          — Water content (Kharif)
  10. NDWI_Rabi            — Water content (Rabi)
  11. MNDWI_Change         — MNDWI(Rabi) - MNDWI(Kharif)

Soil / land surface:
  12. BSI_Kharif           — Bare Soil Index (Kharif)
  13. BSI_Rabi             — Bare Soil Index (Rabi)
  14. BSI_Change           — BSI_Rabi - BSI_Kharif
"""

import numpy as np
import pandas as pd
from pathlib import Path
from loguru import logger

from preprocessing import (
    load_raster, probe_raster, mask_nodata, flatten_valid,
    compute_ndvi, compute_ndwi, compute_mndwi,
    compute_evi, compute_savi, compute_bsi, compute_rvi,
)

# ── Band Configuration ────────────────────────────────────────────────────────
# Adjust these 0-based indices to match your GeoTIFF band order.
# Run `python src/preprocessing.py` to see your raster's band descriptions.

BAND_CFG = {
    # Kharif (pre / dry season)
    "blue_k":  0,
    "green_k": 1,
    "red_k":   2,
    "nir_k":   3,
    "swir1_k": 4,
    "swir2_k": 5,
    # Rabi (post / wet season)
    "blue_r":  6,
    "green_r": 7,
    "red_r":   8,
    "nir_r":   9,
    "swir1_r": 10,
    "swir2_r": 11,
    # Set to None if there is no label band in the raster
    "label":   None,
}

FEATURE_NAMES = [
    "NDVI_Kharif",
    "NDVI_Rabi",
    "NDVI_Change",
    "EVI_Kharif",
    "EVI_Rabi",
    "SAVI_Kharif",
    "SAVI_Rabi",
    "RVI_Kharif",
    "NDWI_Kharif",
    "NDWI_Rabi",
    "MNDWI_Change",
    "BSI_Kharif",
    "BSI_Rabi",
    "BSI_Change",
]


# ── Core Feature Extraction ───────────────────────────────────────────────────

def extract_features(
    image: np.ndarray,
    band_cfg: dict = BAND_CFG,
) -> dict[str, np.ndarray]:
    """
    Extract all 14 physical features from a stacked [C, H, W] image array.

    Args:
        image:    Float32 raster array [C, H, W].
        band_cfg: Band index mapping dict (see BAND_CFG above).

    Returns:
        Dict mapping feature name → 2-D array [H, W].
    """
    b = band_cfg   # shorthand

    # ── Vegetation ────────────────────────────────────────────
    ndvi_k = compute_ndvi(image, nir_idx=b["nir_k"], red_idx=b["red_k"])
    ndvi_r = compute_ndvi(image, nir_idx=b["nir_r"], red_idx=b["red_r"])

    evi_k = compute_evi(image, nir_idx=b["nir_k"], red_idx=b["red_k"], blue_idx=b["blue_k"])
    evi_r = compute_evi(image, nir_idx=b["nir_r"], red_idx=b["red_r"], blue_idx=b["blue_r"])

    savi_k = compute_savi(image, nir_idx=b["nir_k"], red_idx=b["red_k"])
    savi_r = compute_savi(image, nir_idx=b["nir_r"], red_idx=b["red_r"])

    rvi_k = compute_rvi(image, nir_idx=b["nir_k"], red_idx=b["red_k"])

    # ── Water / Moisture ──────────────────────────────────────
    ndwi_k = compute_ndwi(image, green_idx=b["green_k"], nir_idx=b["nir_k"])
    ndwi_r = compute_ndwi(image, green_idx=b["green_r"], nir_idx=b["nir_r"])

    mndwi_k = compute_mndwi(image, green_idx=b["green_k"], swir1_idx=b["swir1_k"])
    mndwi_r = compute_mndwi(image, green_idx=b["green_r"], swir1_idx=b["swir1_r"])

    # ── Soil / Bare Surface ───────────────────────────────────
    bsi_k = compute_bsi(
        image,
        swir1_idx=b["swir1_k"], red_idx=b["red_k"],
        nir_idx=b["nir_k"],     blue_idx=b["blue_k"],
    )
    bsi_r = compute_bsi(
        image,
        swir1_idx=b["swir1_r"], red_idx=b["red_r"],
        nir_idx=b["nir_r"],     blue_idx=b["blue_r"],
    )

    return {
        "NDVI_Kharif":   ndvi_k,
        "NDVI_Rabi":     ndvi_r,
        "NDVI_Change":   ndvi_r - ndvi_k,
        "EVI_Kharif":    evi_k,
        "EVI_Rabi":      evi_r,
        "SAVI_Kharif":   savi_k,
        "SAVI_Rabi":     savi_r,
        "RVI_Kharif":    rvi_k,
        "NDWI_Kharif":   ndwi_k,
        "NDWI_Rabi":     ndwi_r,
        "MNDWI_Change":  mndwi_r - mndwi_k,
        "BSI_Kharif":    bsi_k,
        "BSI_Rabi":      bsi_r,
        "BSI_Change":    bsi_r - bsi_k,
    }


# ── Pixel-to-Row Flattening ───────────────────────────────────────────────────

def features_to_dataframe(
    feature_maps: dict[str, np.ndarray],
    label_map: np.ndarray | None = None,
    nodata_val: float | None = None,
) -> pd.DataFrame:
    """
    Flatten 2-D feature maps → one row per pixel.

    Args:
        feature_maps: Output of extract_features().
        label_map:    Optional [H, W] int array (0=No Change, 1=Change).
        nodata_val:   Pixels with this value in ANY feature are dropped.

    Returns:
        DataFrame with 14 feature columns (+ 'label' if provided).
    """
    names  = list(feature_maps.keys())
    arrays = [feature_maps[n].ravel().astype(np.float32) for n in names]

    # Build valid-pixel mask
    valid = np.ones(arrays[0].shape, dtype=bool)
    for arr in arrays:
        valid &= np.isfinite(arr)
        if nodata_val is not None:
            valid &= (arr != nodata_val)

    if label_map is not None:
        label_flat = label_map.ravel()
        valid &= (label_flat != nodata_val) if nodata_val is not None else np.ones_like(valid)
        valid &= np.isfinite(label_flat.astype(np.float32))

    n_total = valid.shape[0]
    n_valid = valid.sum()
    logger.info(f"Valid pixels: {n_valid:,} / {n_total:,}  ({100*n_valid/n_total:.1f}%)")

    data = {name: arr[valid] for name, arr in zip(names, arrays)}
    if label_map is not None:
        data["label"] = label_map.ravel().astype(np.int32)[valid]

    return pd.DataFrame(data)


# ── Build Feature Matrix (from CSV) ──────────────────────────────────────────

def build_feature_matrix(
    df: pd.DataFrame,
    label_col: str = "label",
    feature_cols: list[str] | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """
    Convert a feature DataFrame to numpy X [n, 14] and y [n] or None.
    """
    cols = feature_cols or FEATURE_NAMES
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing feature columns in DataFrame: {missing}")

    X = df[cols].values.astype(np.float32)
    y = df[label_col].values.astype(np.int32) if label_col in df.columns else None
    return X, y


# ── End-to-End Raster → Processed CSV ────────────────────────────────────────

def raster_to_feature_csv(
    raster_path: str | Path,
    output_csv: str | Path = "data/processed/features.csv",
    band_cfg: dict = BAND_CFG,
    nodata_val: float | None = None,
    chunk_rows: int = 1000,
) -> pd.DataFrame:
    """
    Load the full raster → extract features → save to CSV.

    For very large rasters (> 1 GB) this processes in row-chunks to
    avoid loading all features (14 maps) simultaneously in RAM.

    Args:
        raster_path: Path to the stacked GeoTIFF.
        output_csv:  Destination CSV path.
        band_cfg:    Band index mapping.
        nodata_val:  Override nodata value (None = use raster metadata).
        chunk_rows:  Rows to process per chunk (tune for your RAM).

    Returns:
        The combined feature DataFrame.
    """
    logger.info(f"Processing: {Path(raster_path).name}")
    info = probe_raster(raster_path)

    # Resolve nodata
    nd = nodata_val if nodata_val is not None else info["nodata"]

    dfs = []
    with rasterio.open(raster_path) as src:
        height, width = src.height, src.width
        n_chunks = (height + chunk_rows - 1) // chunk_rows
        logger.info(f"Processing {n_chunks} row-chunks of {chunk_rows} rows …")

        for chunk_idx in range(n_chunks):
            row_off = chunk_idx * chunk_rows
            actual_rows = min(chunk_rows, height - row_off)

            from rasterio.windows import Window
            window = Window(0, row_off, width, actual_rows)
            chunk = src.read(window=window).astype(np.float32)

            # Replace nodata before computations
            if nd is not None:
                chunk[chunk == nd] = np.nan

            feat_maps = extract_features(chunk, band_cfg=band_cfg)

            # Label band (if present)
            label_map = None
            if band_cfg.get("label") is not None:
                label_map = chunk[band_cfg["label"]]

            chunk_df = features_to_dataframe(feat_maps, label_map=label_map, nodata_val=None)
            dfs.append(chunk_df)

            pct = (chunk_idx + 1) / n_chunks * 100
            logger.info(f"  Chunk {chunk_idx+1}/{n_chunks}  ({pct:.0f}%)  → {len(chunk_df):,} valid pixels")

    df = pd.concat(dfs, ignore_index=True)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    logger.info(f"Feature CSV saved → {output_csv}  shape={df.shape}")
    return df


# ── Needs rasterio import inside function for chunk reading ─────────────────
import rasterio
from rasterio.windows import Window


if __name__ == "__main__":
    import sys
    raster = r"data/raw/chikmagalur_dataset_final.tif"
    logger.info("=== Band Probe ===")
    probe_raster(raster)
    logger.info("\nEdit BAND_CFG in feature_engineering.py to match band indices above.")
    logger.info("Then run:  python src/feature_engineering.py --extract")
    if "--extract" in sys.argv:
        raster_to_feature_csv(raster)
