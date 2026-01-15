"""
Metrics module for CT body composition analysis.

This module provides functions to:
- Locate paired cropped CT scans and segmentation masks.
- Compute tissue volumes, eroded volumes, and HU median values.
- Aggregate metrics for muscle and fat compartments.
- Save results to a timestamped CSV file.

Main entry point:
    calculate_metrics(root)

The workflow produces quantitative body composition metrics from
cropped CT scans and their corresponding tissue segmentations.
"""

# Import modules ------------------------------------------------------------
import os
from pathlib import Path
import datetime
import numpy as np
import nibabel as nib
import pandas as pd
from scipy.ndimage import binary_erosion, generate_binary_structure


# Assign Constants ------------------------------------------------------------
MUSCLE_LABEL = 1
SAT_LABEL    = 2
VAT_LABEL    = 3
MFAT_LABEL   = 4

BONE_WIN = (150.0, 1500.0)  # HU window for filtered bone medians
MUSCLE_WIN = (-29.0, 150.0)    # HU window for muscle "filtered" median
FAT_WIN    = (-190.0, -30.0)   # HU window for fat "filtered" medians
BODY_HU_THRESHOLD = -500.0


# Support functions ---------------------------------------------------------
def get_desktop() -> Path:
    """
    Return the path to the user's Desktop, checking both the local
    and OneDrive locations.

    Returns
    -------
    Path
        Path to the Desktop directory.

    Raises
    ------
    RuntimeError
        If no Desktop folder is found.
    """
    home = Path.home()
    candidates = [
        home / "Desktop",
        home / "OneDrive" / "Desktop",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise RuntimeError("Desktop folder not found")


# Primary functions ------------------------------------------------------------
def _validate_input_root(root: str | Path) -> Path:
    """
    Validate and resolve input root path for metrics calculation.

    Parameters
    ----------
    root : str | Path
        Directory containing cropped scans and segmentation outputs.

    Returns
    -------
    Path
        Resolved and validated root directory.

    Raises
    ------
    RuntimeError
        If the path does not exist or is not a directory.
    """
    p = Path(os.path.expandvars(str(root))).expanduser().resolve()
    if not p.exists():
        raise RuntimeError(f"Root not found: {p}")
    if not p.is_dir():
        raise RuntimeError(f"Root must be a directory: {p}")
    return p

def _collect_files(root: Path) -> list[tuple[Path, Path]]:
    """
    Locate cropped scans and their paired segmentation files.

    Parameters
    ----------
    root : Path
        Root directory to search recursively.

    Returns
    -------
    list of tuple[Path, Path]
        List of (cropped_scan, segmentation) file pairs, sorted by path.
    """
    pairs: list[tuple[Path, Path]] = []
    for cropped in root.rglob("Tissue_Segmentation/cropped_scan.nii.gz"):
        seg = cropped.parent / "tissue_segmentation.nii.gz"
        if seg.exists():
            pairs.append((cropped, seg))
        else:
            print(f"[warn] Missing segmentation next to: {cropped}")
    return sorted(pairs, key=lambda t: t[0].as_posix().lower())

def _compute_metrics_for_case(cropped_scan: Path, seg_path: Path) -> dict:
    """
    Compute body composition metrics for a single case.

    Parameters
    ----------
    cropped_scan : Path
        Cropped CT scan file (.nii.gz).
    seg_path : Path
        Tissue segmentation file (.nii.gz).

    Returns
    -------
    dict
        Dictionary containing voxel geometry, tissue volumes,
        eroded volumes, HU medians, and body volume.
    """
    def _erode_mask(mask: np.ndarray, iterations: int = 1) -> np.ndarray:
        if not np.any(mask):
            return mask
        selem = generate_binary_structure(rank=3, connectivity=1)
        eroded = binary_erosion(mask, structure=selem, iterations=iterations, border_value=0)
        return eroded if np.any(eroded) else mask

    def _median(vals: np.ndarray) -> float:
        return float(np.median(vals)) if vals.size else float("nan")

    def _median_filtered(vals: np.ndarray, lo: float, hi: float) -> float:
        v = vals[(vals >= lo) & (vals <= hi)]
        return float(np.median(v)) if v.size else float("nan")

    img = nib.load(str(cropped_scan))
    seg = nib.load(str(seg_path))
    if img.shape != seg.shape:
        raise RuntimeError(f"Image/segmentation shape mismatch: {img.shape} vs {seg.shape}")
    if not np.allclose(img.affine, seg.affine, atol=1e-3):
        raise RuntimeError("Image/segmentation affine mismatch.")

    img_data = img.get_fdata()
    seg_data = seg.get_fdata()

    sx, sy, sz = img.header.get_zooms()[:3]
    voxel_vol = float(sx * sy * sz)
    slices = int(img_data.shape[2])
    slab_height_mm = float(slices * sz)

    # masks
    m_mus  = seg_data == MUSCLE_LABEL
    m_sat  = seg_data == SAT_LABEL
    m_vat  = seg_data == VAT_LABEL
    m_mfat = seg_data == MFAT_LABEL
    m_fat  = m_sat | m_vat | m_mfat

    # eroded
    m_mus_e  = _erode_mask(m_mus)
    m_sat_e  = _erode_mask(m_sat)
    m_vat_e  = _erode_mask(m_vat)
    m_mfat_e = _erode_mask(m_mfat)
    m_fat_e  = m_sat_e | m_vat_e | m_mfat_e

    # volumes
    vol_mus  = float(np.count_nonzero(m_mus)  * voxel_vol)
    vol_sat  = float(np.count_nonzero(m_sat)  * voxel_vol)
    vol_vat  = float(np.count_nonzero(m_vat)  * voxel_vol)
    vol_mfat = float(np.count_nonzero(m_mfat) * voxel_vol)
    vol_fat  = float(np.count_nonzero(m_fat)  * voxel_vol)

    evol_mus  = float(np.count_nonzero(m_mus_e)  * voxel_vol)
    evol_sat  = float(np.count_nonzero(m_sat_e)  * voxel_vol)
    evol_vat  = float(np.count_nonzero(m_vat_e)  * voxel_vol)
    evol_mfat = float(np.count_nonzero(m_mfat_e) * voxel_vol)
    evol_fat  = float(np.count_nonzero(m_fat_e)  * voxel_vol)

    # HU values
    mus_vals  = img_data[m_mus];   mus_vals_e  = img_data[m_mus_e]
    sat_vals  = img_data[m_sat];   sat_vals_e  = img_data[m_sat_e]
    vat_vals  = img_data[m_vat];   vat_vals_e  = img_data[m_vat_e]
    mfat_vals = img_data[m_mfat];  mfat_vals_e = img_data[m_mfat_e]
    tfat_vals = img_data[m_fat];   tfat_vals_e = img_data[m_fat_e]

    return {
        "case": cropped_scan.parent.parent.parent.name,
        "scan_path": str(cropped_scan),
        "seg_path": str(seg_path),
        "spacing_x_mm": sx, "spacing_y_mm": sy, "spacing_z_mm": sz,
        "slices": slices, "slab_height_mm": slab_height_mm, "voxel_volume_mm3": voxel_vol,

        "muscle_volume_mm3": vol_mus,
        "sat_volume_mm3": vol_sat,
        "vat_volume_mm3": vol_vat,
        "mfat_volume_mm3": vol_mfat,
        "total_fat_volume_mm3": vol_fat,

        "muscle_volume_eroded_mm3": evol_mus,
        "sat_volume_eroded_mm3": evol_sat,
        "vat_volume_eroded_mm3": evol_vat,
        "mfat_volume_eroded_mm3": evol_mfat,
        "total_fat_volume_eroded_mm3": evol_fat,

        "muscle_median_hu": _median(mus_vals),
        "muscle_median_hu_eroded": _median(mus_vals_e),
        "muscle_median_hu_filtered": _median_filtered(mus_vals, *MUSCLE_WIN),

        "sat_median_hu": _median(sat_vals),
        "sat_median_hu_eroded": _median(sat_vals_e),
        "sat_median_hu_filtered": _median_filtered(sat_vals, *FAT_WIN),

        "vat_median_hu": _median(vat_vals),
        "vat_median_hu_eroded": _median(vat_vals_e),
        "vat_median_hu_filtered": _median_filtered(vat_vals, *FAT_WIN),

        "mfat_median_hu": _median(mfat_vals),
        "mfat_median_hu_eroded": _median(mfat_vals_e),
        "mfat_median_hu_filtered": _median_filtered(mfat_vals, *FAT_WIN),

        "total_fat_median_hu": _median(tfat_vals),
        "total_fat_median_hu_eroded": _median(tfat_vals_e),
        "total_fat_median_hu_filtered": _median_filtered(tfat_vals, *FAT_WIN),

        "body_volume_mm3": float(np.count_nonzero(img_data > BODY_HU_THRESHOLD) * voxel_vol),
    }

def _save_metrics_to_csv(metrics_list: list[dict], output_csv: Path) -> None:
    """
    Save calculated metrics to a CSV file.

    Parameters
    ----------
    metrics_list : list of dict
        Metrics for all processed cases.
    output_csv : Path
        Output CSV file path.
    """
    df = pd.DataFrame(metrics_list)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Saved metrics to {output_csv}")


# Main function ------------------------------------------------------------
def calculate_metrics(root: str | Path) -> None:
    """
    Compute body composition metrics for all cropped scans and their
    corresponding tissue segmentations under a given root directory.

    Workflow
    --------
    1. Recursively search for pairs of:
         - cropped_scan.nii.gz
         - tissue_segmentation.nii.gz
       under `root`.
    2. For each case, compute volumes, median HU values (raw, eroded, and
       window-filtered), and body volume.
    3. Save results into a timestamped CSV file at the root.

    Parameters
    ----------
    root : str | Path
        Directory to search for cropped scans and segmentations.

    Raises
    ------
    RuntimeError
        If no valid file pairs are found under `root`.
    """
    root = _validate_input_root(root)
    file_pairs = _collect_files(root)
    if not file_pairs:
        raise RuntimeError(f"No segmentation outputs found under {root}")

    metrics_all: list[dict] = []
    for cropped, seg in file_pairs:
        metrics_all.append(_compute_metrics_for_case(cropped, seg))

    timestamp = datetime.datetime.now().strftime("%d-%b-%Y_%H-%M-%S")
    out_csv = Path(root) / f"body_composition_3d_({timestamp}).csv"
    _save_metrics_to_csv(metrics_all, out_csv)

if __name__ == "__main__":
    calculate_metrics=get_desktop() / "Segmentation_Test"