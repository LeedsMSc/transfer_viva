"""
Analyse & Split a DICOM Series (with review CSVs)
=================================================

Overview
--------
Given a folder that contains **one DICOM series** (non-recursive), this script:

1) Builds a per-file metadata table using lightweight pydicom header reads.
2) Derives simple slice-geometry features (ZPosition, ZRank, ZGap).
3) Writes a set of **standard review CSVs** (FileSysOrder, FileName, InstanceNumber, ZPosition, ZRank)
   to a chosen output directory.
4) Splits the series into two subfolders inside the source directory
   (`Scan One/`, `Scan Two/`) using a threshold on a selected column
   (default: `InstanceNumber`).

What is produced
----------------
- **CSV review files** in the output folder (default: Desktop/Pipeline_Helpers/Scan_To_Split):
  - `FileSysOrder.csv`    — original discovery order.
  - `FileName.csv`        — sorted by file name; includes `ZGap`.
  - `InstanceNumber.csv`  — sorted by InstanceNumber; includes `ZGap`.
  - `ZPosition.csv`       — sorted by derived Z position; includes `ZGap`.
  - `ZRank.csv`           — sorted by dense rank of Z; includes `ZGap`.

- **Folder split** inside the source series folder:
  - `Scan One/` — files whose chosen split column is **< split_by_threshold**
  - `Scan Two/` — files whose chosen split column is **>= split_by_threshold**

Per-file columns
----------------
Each row in the tables corresponds to one DICOM file:
- `FileSysOrder`, `FilePath`, `FileName`
- `AccessionNumber`, `StudyInstanceUID`, `SeriesInstanceUID`, `SOPInstanceUID`
- `SliceThickness`, `InstanceNumber`
- `ZPosition` (projection of IPP onto image normal), `ZRank` (dense rank), `ZGap` (abs diff of ZPosition in sorted view)

Key assumptions & behavior
--------------------------
- The target folder contains a **single** SeriesInstanceUID. If multiple are found,
  a `RuntimeError` is raised (by design).
- Header reads are done with `pydicom` using `stop_before_pixels=True`, so pixel data
  is not required.
- If required geometry tags are missing, derived fields (e.g., `ZPosition`) may be
  empty; sort-based CSVs are still written where possible.
- Files are **copied** (not moved) when creating `Scan One/` and `Scan Two/`.

Main entry point
----------------
`analyse_and_split_series(source_dir, *, csv_out_default=None, sort_by="InstanceNumber",
                          split_by="InstanceNumber", split_by_threshold=24)`

Parameters
----------
- `source_dir`: Path to the series folder (must exist; non-recursive).
- `csv_out_default`: Where to write the review CSVs. If `None`, defaults to
  `Desktop/Pipeline_Helpers/Scan_To_Split`. The directory is created if missing.
- `sort_by`: Column name (or singleton list/tuple) to validate/produce an additional view.
  Standard views are always produced; this allows ensuring a specific view exists.
- `split_by`: Column name (or singleton list/tuple) used to split files into
  `Scan One` / `Scan Two`. Defaults to `InstanceNumber`.
- `split_by_threshold`: Integer threshold used with `split_by`.

Safety checks
-------------
- Validates the source directory.
- Validates that CSV output is not written **inside** source to avoid recursion
  (`_assert_safe_copy`).
- Creates the CSV output directory if needed.

Typical usage
-------------
As a script:

    if __name__ == "__main__":
        SOURCE_DIR_DEFAULT = _get_desktop() / "Pipeline_Helpers" / "Scan_To_Split" / "BODY_STD"
        CSV_OUT_DEFAULT    = _get_desktop() / "Pipeline_Helpers" / "Scan_To_Split"
        analyse_and_split_series(
            source_dir=SOURCE_DIR_DEFAULT,
            csv_out_default=CSV_OUT_DEFAULT,
            sort_by="InstanceNumber",
            split_by="InstanceNumber",
            split_by_threshold=77,
        )

Notes
-----
- The script writes CSVs via `_save_to_csv`, creating parent folders as needed.
- Subfolder names are fixed as `Scan One` / `Scan Two`.
- Re-running will overwrite CSVs; existing subfolder files are re-copied.
"""

# Import modules ------------------------------------------------------------
import os
import shutil
from pathlib import Path
from typing import Dict, Any, Iterable

import numpy as np
import pandas as pd
import pydicom
from pydicom.dataset import Dataset


# Support functions ---------------------------------------------------------
def _get_desktop() -> Path:
    """
    Return the user's Desktop path, checking both local and OneDrive locations.
    """
    home = Path.home()
    for c in (home / "Desktop", home / "OneDrive" / "Desktop"):
        if c.exists():
            return c
    raise RuntimeError("Desktop folder not found")


# Primary functions ----------------------------------------------------------
def _save_to_csv(records: list[dict], output_csv: Path) -> None:
    """
    Write a list of record dicts to a CSV file.
    """
    if not records:
        raise RuntimeError("No rows to save.")
    df = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)

def _validate_src(src: str | Path) -> Path:
    """
    Resolve and validate the *source* directory.

    - Expands environment variables and `~`.
    - Resolves to an absolute path.
    - Ensures the path exists and is a directory.

    Parameters
    ----------
    src : str | Path
        Path to the input (e.g., DICOM tree) that must already exist.

    Returns
    -------
    Path
        The resolved absolute path to the source directory.

    Raises
    ------
    RuntimeError
        If the path does not exist or is not a directory.
    """
    p = Path(src).expanduser().resolve()
    if not p.exists():
        raise RuntimeError(f"Source folder does not exist: {p}")
    if not p.is_dir():
        raise RuntimeError(f"Source must be a directory: {p}")
    return p

def _validate_dest(dst: str | Path) -> Path:
    """
    Resolve and validate the *destination parent* directory.

    Use this to verify the parent of your intended output folder exists.
    For example, if you plan to write to `<parent>/NIfTI_Converted`, pass
    `<parent>` here; the child output folder can then be created later.

    - Expands environment variables and `~`.
    - Resolves to an absolute path.
    - Ensures the path exists and is a directory.

    Parameters
    ----------
    dst : str | Path
        Path to the directory that must already exist (typically the parent
        of the final output folder).

    Returns
    -------
    Path
        The resolved absolute path to the destination parent directory.

    Raises
    ------
    RuntimeError
        If the path does not exist or is not a directory.
    """
    p = Path(os.path.expandvars(str(dst))).expanduser().resolve()
    if not p.exists():
        raise RuntimeError(f"Output root not found: {p}")
    if not p.is_dir():
        raise RuntimeError(f"Output root must be a directory: {p}")
    return p

def _assert_safe_copy(
    src_dir: Path,
    dst_dir: Path,
    out_subdirs: Iterable[str] = ("Scan_To_Split",),
) -> None:
    """
    Prevent accidental writes into the source tree.
    """
    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()

    if src_dir == dst_dir:
        raise RuntimeError("Input and output roots must be different.")

    try:
        dst_dir.relative_to(src_dir)
        raise RuntimeError("Output root cannot be inside input.")
    except ValueError:
        pass

    for sub in out_subdirs:
        out_path = (dst_dir / sub).resolve()
        try:
            out_path.relative_to(src_dir)
            raise RuntimeError(
                f"Output folder '{sub}' would be inside the input. Choose a different destination."
            )
        except ValueError:
            pass

def _select_dicom_files(folder: str | Path) -> Iterable[Path]:
    """
    Yield DICOM file paths by probing SOPInstanceUID; skip non-files and non-DICOMs.
    """
    p = Path(folder)
    for f in p.iterdir():
        if not f.is_file():
            continue
        try:
            pydicom.dcmread(f, stop_before_pixels=True, force=True, specific_tags=["SOPInstanceUID"])
            yield f
        except Exception:
            continue

def _add_zposition(ds: Dataset) -> Dict[str, Any]:
    """
    Compute slice position along the normal to the image plane (ZPosition).
    """
    out: Dict[str, Any] = {}
    try:
        iop = np.array([float(x) for x in ds.ImageOrientationPatient])
        row, col = iop[:3], iop[3:]
        normal = np.cross(row, col)
        ipp = np.array([float(x) for x in ds.ImagePositionPatient])
        out["ZPosition"] = float(np.dot(ipp, normal))
    except Exception:
        pass
    return out

def _add_zrank(
    df: pd.DataFrame,
    *,
    z_col: str = "ZPosition",
    group_col: str | None = None,
    decimals: int = 3,
    ascending: bool = True,
    method: str = "dense",
    out_col: str = "ZRank",
) -> pd.DataFrame:
    """
    Add rank of z positions to df. Equal z (within rounding tolerance) share the same rank.
    """
    if z_col not in df.columns:
        return df.copy()

    out = df.copy()
    zkey = out[z_col].round(decimals)
    rank_kwargs = dict(ascending=ascending, method=method, na_option="keep")

    if group_col and group_col in out.columns:
        out[out_col] = zkey.groupby(out[group_col]).rank(**rank_kwargs).astype("Int64")
    else:
        out[out_col] = zkey.rank(**rank_kwargs).astype("Int64")

    return out

def _sort_and_add_zgap(df: pd.DataFrame, sort_by: str) -> pd.DataFrame:
    """
    Sort a DataFrame by `sort_by` and add a ZGap column from ZPosition.
    """
    if sort_by not in df.columns:
        raise ValueError(f"Column '{sort_by}' not in DataFrame.")
    if "ZPosition" not in df.columns:
        raise ValueError("Column 'ZPosition' not in DataFrame.")

    out = df.copy()
    try:
        out[sort_by] = pd.to_numeric(out[sort_by])
    except (ValueError, TypeError):
        pass

    out = out.sort_values(sort_by, ascending=True, kind="mergesort").reset_index(drop=True)
    z = pd.to_numeric(out["ZPosition"], errors="coerce").round(3)
    out["ZGap"] = z.diff().abs().fillna(0)
    return out

def _read_dicom_series_table(folder: str | Path) -> pd.DataFrame:
    """
    Build a per-file table for a single series folder.
    """
    rows: list[Dict[str, Any]] = []
    series_uids: set[str] = set()

    files = sorted(_select_dicom_files(folder), key=lambda p: p.name.lower())
    for i, f in enumerate(files, start=1):
        ds: Dataset = pydicom.dcmread(f, stop_before_pixels=True, force=True)

        row: Dict[str, Any] = {
            "FileSysOrder": f"{i:04d}",
            "FilePath": str(f),
            "FileName": f.name,
        }
        for k in (
            "AccessionNumber",
            "StudyInstanceUID",
            "SeriesInstanceUID",
            "SOPInstanceUID",
            "SliceThickness",
            "InstanceNumber",
        ):
            if hasattr(ds, k):
                row[k] = getattr(ds, k)

        row.update(_add_zposition(ds))
        rows.append(row)

        if hasattr(ds, "SeriesInstanceUID"):
            series_uids.add(ds.SeriesInstanceUID)

    if len(series_uids) > 1:
        raise RuntimeError(
            f"Found multiple SeriesInstanceUIDs in folder ({len(series_uids)}). "
            "Point to a single series folder."
        )

    df = pd.DataFrame(rows)
    df = _add_zrank(df, z_col="ZPosition", out_col="ZRank")
    df["ZGap"] = pd.to_numeric(df["ZPosition"], errors="coerce").diff().fillna(0).round(3)

    key_cols = [
        "FileSysOrder",
        "FilePath",
        "FileName",
        "AccessionNumber",
        "StudyInstanceUID",
        "SeriesInstanceUID",
        "SOPInstanceUID",
        "SliceThickness",
        "InstanceNumber",
        "ZPosition",
        "ZRank",
        "ZGap",
    ]
    return df.reindex(columns=key_cols)

def _split_to_subfolders(
        folder: str | Path, scan_one_files: list[str], scan_two_files: list[str]
    ) -> None:
    """
    Copy files into 'Scan One' and 'Scan Two' subfolders under `folder`.
    """
    folder = Path(folder)
    out1 = folder / "Scan One"
    out2 = folder / "Scan Two"
    out1.mkdir(exist_ok=True)
    out2.mkdir(exist_ok=True)

    for fn in scan_one_files:
        src = folder / fn
        if src.exists():
            shutil.copy2(src, out1 / fn)

    for fn in scan_two_files:
        src = folder / fn
        if src.exists():
            shutil.copy2(src, out2 / fn)

def _norm_col(c: str | list | tuple) -> str:
    """
    Normalize a column specifier to a plain string.

    Accepts a string or a singleton sequence (list/tuple). If a list/tuple is
    provided, the first element is used. Leading/trailing whitespace is stripped.

    Examples
    --------
    _norm_col("InstanceNumber")        -> "InstanceNumber"
    _norm_col(["InstanceNumber"])      -> "InstanceNumber"
    _norm_col(("InstanceNumber",))     -> "InstanceNumber"
    _norm_col([])                      -> ""
    """
    if isinstance(c, (list, tuple)):
        c = c[0] if c else ""
    return str(c).strip()


# Main function -------------------------------------------------------------
def analyse_and_split_series(
    source_dir: str | Path,
    *,
    csv_out_default: str | Path | None = None,
    sort_by: str | list | tuple = "InstanceNumber",
    split_by: str | list | tuple = "InstanceNumber",
    split_by_threshold: int = 24,
    ) -> Path:
    """
    Build review CSVs (FileSysOrder, FileName, InstanceNumber, ZPosition, ZRank)
    and split a two-phase series by a threshold on the chosen `split_by` column.
    """
    sort_by = _norm_col(sort_by)
    split_by = _norm_col(split_by)

    src_folder = _validate_src(source_dir)

    out_root = (
        Path(csv_out_default).expanduser().resolve()
        if csv_out_default
        else (_get_desktop() / "Pipeline_Helpers" / "Scan_To_Split")
    )
    out_parent = _validate_dest(out_root.parent)
    _assert_safe_copy(src_folder, out_parent, out_subdirs=(out_root.name,))
    out_root.mkdir(parents=True, exist_ok=True)

    df = _read_dicom_series_table(src_folder)

    # Always produce the standard review CSVs
    views: dict[str, pd.DataFrame] = {
        "FileSysOrder": df.copy(),
        "FileName": _sort_and_add_zgap(df, "FileName"),
        "InstanceNumber": _sort_and_add_zgap(df, "InstanceNumber"),
        "ZPosition": _sort_and_add_zgap(df, "ZPosition"),
        "ZRank": _sort_and_add_zgap(df, "ZRank"),
    }

    # Save the standard CSVs
    for name, view in views.items():
        _save_to_csv(view.to_dict(orient="records"), out_root / f"{name}.csv")

    # Determine the view used for splitting
    if split_by in views:
        df_split = views[split_by]
    else:
        if split_by not in df.columns:
            raise RuntimeError(f"Column not found for splitting: '{split_by}'")
        df_split = _sort_and_add_zgap(df, split_by)
        _save_to_csv(df_split.to_dict(orient="records"), out_root / f"{split_by}.csv")

    # Split using the chosen column/threshold
    split_vals = pd.to_numeric(df_split[split_by], errors="coerce")
    scan_one_files = (
        df_split.loc[split_vals < split_by_threshold, "FileName"].dropna().astype(str).tolist()
    )
    scan_two_files = (
        df_split.loc[split_vals >= split_by_threshold, "FileName"].dropna().astype(str).tolist()
    )

    _split_to_subfolders(src_folder, scan_one_files, scan_two_files)
    return out_root

if __name__ == "__main__":
    # Set defaults
    SOURCE_DIR_DEFAULT = _get_desktop() / "Pipeline_Helpers" / "Scan_To_Split" / "BODY_STD"
    CSV_OUT_DEFAULT = _get_desktop() / "Pipeline_Helpers" / "Scan_To_Split"
    SORT_BY_DEFAULT = "InstanceNumber"
    SPLIT_BY_DEFAULT = "InstanceNumber"
    SPLIT_BY_THRESHOLD_DEFAULT = 77

    # Run function
    analyse_and_split_series(
        source_dir=SOURCE_DIR_DEFAULT,
        csv_out_default=CSV_OUT_DEFAULT,
        sort_by= SORT_BY_DEFAULT,
        split_by= SPLIT_BY_DEFAULT,
        split_by_threshold=SPLIT_BY_THRESHOLD_DEFAULT,
    )
