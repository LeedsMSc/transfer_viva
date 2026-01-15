"""
Build a DICOM Manifest (deterministic IDs + planned tags/paths)
===============================================================

Overview
--------
This script scans a two-level DICOM folder tree:

    <source_dir>/<PatientFolder>/<StudyFolder>/(DICOM files)

For each **StudyFolder** (i.e., one scan folder), it reads the first
readable DICOM file, extracts key header fields, and constructs a
**deterministic mapping** to new IDs and folder names:

- Patient ID:  cadfrail_id        → e.g., "CadFrail_0001"
- Study  ID:   cadfrail_study_id  → e.g., "CadFrail_0001_S01"
- New path:    cadfrail_id/cadfrail_study_id

The result is a single CSV **manifest** with the current (Orig*) values,
and the planned replacement tag values and folder paths (Replacement*).

What it produces
----------------
A single CSV written to `manifest_csv` containing one row per scan folder,
with columns:

Current DICOM info
- `OrigPatientName`, `OrigStudyID`, `OrigAccessionNumber`
- `StudyDescription`, `SliceThickness`, `SpacingBetweenSlices`, `Pitch`, `Kernel`

Folder identity & current locations
- `OrigPatientFolder`, `OrigEventFolder`
- `OrigRelPath` (PatientFolder/StudyFolder)
- `OrigAbsPath` (absolute path to current study folder)
- `OrigSourceRoot` (the absolute source root)

Planned replacements (IDs, tags, folders)
- `ReplacementPatientName`      (cadfrail_id)
- `ReplacementStudyID`          (cadfrail_id)
- `ReplacementAccessionNumber`  (cadfrail_study_id)
- `ReplacementPatientFolder`    (cadfrail_id)
- `ReplacementEventFolder`      (cadfrail_study_id)
- `ReplacementRelPath`          (cadfrail_id/cadfrail_study_id)

Deterministic numbering
-----------------------
- Patients are numbered by a **natural sort** of `PatientFolder`.
- Within each patient, studies are numbered by a natural sort of
  `StudyFolder`.
- Formatting is configurable:
  - `prefix` (default `"CadFrail_"`)
  - `top_width` width for patient numbers (default `4`, e.g., 0001)
  - `child_label` (default `"S"`, yielding S01, S02, …)
  - `child_width` width for the child index (default `2`)

Assumptions & behavior
----------------------
- The script assumes a **two-level** folder layout (patient → study).
- For each study folder, the **first readable** DICOM header is used to
  populate the “Orig*” fields (pixel data not required).
- If a header field is missing, the corresponding value may be empty.
- The mapping step validates that required mapping columns are present,
  non-empty, and non-duplicated.

Main entry point
----------------
`build_dicom_manifest(source_dir, manifest_csv, *, prefix="CadFrail_", top_width=4, child_label="S", child_width=2) -> Path`

Parameters
----------
- `source_dir`   : Root of the DICOM tree (must exist).
- `manifest_csv` : Path to the CSV to be written (parent must exist).
- `prefix`       : String prepended to patient IDs (default `"CadFrail_"`).
- `top_width`    : Zero-pad width for patient index (default `4`).
- `child_label`  : Label between patient ID and study index (default `"S"`).
- `child_width`  : Zero-pad width for study index (default `2`).

Typical usage
-------------
As a script with the provided defaults:

    if __name__ == "__main__":
        PIPELINE_OUT      = _get_desktop() / "Pipeline_Output_Test"
        INPUT_DIR_DEFAULT = PIPELINE_OUT / "Folders_Pruned"
        MANIFEST_CSV      = PIPELINE_OUT / "manifest.csv"
        build_dicom_manifest(
            source_dir=INPUT_DIR_DEFAULT,
            manifest_csv=MANIFEST_CSV,
            prefix="CadFrail_",
            top_width=4,
            child_label="S",
            child_width=2,
        )

Notes
-----
- CSV writing uses `_save_to_csv` and will create parent folders if needed.
- No files are modified or moved; this is a **read-only** analysis step that
  prepares a manifest for downstream renaming/tagging processes.
"""

# Import modules ------------------------------------------------------------
import os
import re
from pathlib import Path
import pandas as pd
import pydicom
from pydicom.errors import InvalidDicomError


# Support functions ---------------------------------------------------------
def _get_desktop() -> Path:
    """
    Return the user's Desktop path, checking both local and OneDrive locations.
    """
    home = Path.home()
    for c in (home / "OneDrive" / "Desktop", home / "Desktop"):
        if c.exists():
            return c
    raise RuntimeError("Desktop folder not found")

def _save_to_csv(records: list[dict], output_csv: Path) -> None:
    """
    Write a list of record dicts to a CSV file.
    """
    if not records:
        raise RuntimeError("No rows to save.")
    df = pd.DataFrame(records)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)


# Primary functions ---------------------------------------------------------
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

def _extract_dicom_summary(src_path: Path) -> pd.DataFrame:
    """
    Build one summary row per scan folder (second-level child).
    Folder identity:
      - PatientFolder = outermost folder under src_path
      - StudyFolder   = nested folder under each PatientFolder

    DICOM header fields are taken from the first readable file found in the scan folder.
    """
    if not src_path.is_dir():
        raise RuntimeError(f"Source folder does not exist: {src_path}")

    def _natural_key(p: Path) -> tuple:
        parts = re.split(r"(\d+)", p.name.lower())
        return tuple(int(s) if s.isdigit() else s for s in parts)

    def _multi_to_str(v) -> str:
        from pydicom.multival import MultiValue
        if isinstance(v, MultiValue):
            return " ".join(str(x) for x in v)
        return "" if v is None else str(v)

    def _to_float(v):
        try:
            return float(v)
        except Exception:
            return None

    def _probe_first_dicom(root_dir: Path):
        for r, _d, files in os.walk(root_dir):
            for fname in files:
                fpath = Path(r) / fname
                try:
                    return pydicom.dcmread(fpath, stop_before_pixels=True, force=False)
                except InvalidDicomError:
                    continue
                except Exception:
                    continue
        return None

    rows: list[dict] = []
    patient_dirs = sorted((p for p in src_path.iterdir() if p.is_dir()), key=_natural_key)

    for pat_dir in patient_dirs:
        patient_folder = pat_dir.name
        scan_dirs = sorted((p for p in pat_dir.iterdir() if p.is_dir()), key=_natural_key)
        for scan_dir in scan_dirs:
            study_folder = scan_dir.name
            ds = _probe_first_dicom(scan_dir)

            PatientName = str(getattr(ds, "PatientName", "")).strip() if ds else ""
            StudyID = str(getattr(ds, "StudyID", "")).strip() if ds else ""
            AccessionNumber = str(getattr(ds, "AccessionNumber", "")).strip() if ds else ""
            StudyDescription = _multi_to_str(getattr(ds, "StudyDescription", None)).strip() if ds else ""
            SliceThickness = _to_float(getattr(ds, "SliceThickness", None)) if ds else None
            SpacingBetweenSlices = _to_float(getattr(ds, "SpacingBetweenSlices", None)) if ds else None
            SpiralPitchFactor = _to_float(getattr(ds, "SpiralPitchFactor", None)) if ds else None
            ConvolutionKernel = _multi_to_str(getattr(ds, "ConvolutionKernel", None)).strip() if ds else ""

            rows.append(
                {
                    "PatientFolder": patient_folder,     # outermost folder
                    "StudyFolder": study_folder,         # nested scan folder
                    "PatientName": PatientName,
                    "StudyID": StudyID,
                    "AccessionNumber": AccessionNumber,
                    "StudyDescription": StudyDescription,
                    "SliceThickness": SliceThickness,
                    "SpacingBetweenSlices": SpacingBetweenSlices,
                    "Pitch": SpiralPitchFactor,
                    "Kernel": ConvolutionKernel,
                }
            )

    return pd.DataFrame.from_records(
        rows,
        columns=[
            "PatientFolder",
            "StudyFolder",
            "PatientName",
            "StudyID",
            "AccessionNumber",
            "StudyDescription",
            "SliceThickness",
            "SpacingBetweenSlices",
            "Pitch",
            "Kernel",
        ],
    )

def _build_update_map(
    df: pd.DataFrame,
    *,
    prefix: str = "CadFrail_",
    top_width: int = 4,
    child_label: str = "S",
    child_width: int = 2,
) -> pd.DataFrame:
    """
    Add deterministic IDs and target folder names to the summary DF (no I/O).
    Requires one row per scan folder. Returns a copy with extra columns:
      - cadfrail_id          (numeric patient ID)
      - cadfrail_study_id    (numeric scan ID)
      - orig_rel_path        (PatientFolder/StudyFolder)
      - new_rel_path         (cadfrail_id/cadfrail_study_id)
    """
    if df.empty:
        raise RuntimeError("No rows to map.")

    df = df.copy()

    # Ensure we have the original relative path column (PatientFolder/StudyFolder)
    if "orig_rel_path" not in df.columns:
        if {"PatientFolder", "StudyFolder"}.issubset(df.columns):
            df["orig_rel_path"] = df["PatientFolder"].astype(str) + "/" + df["StudyFolder"].astype(str)
        else:
            raise RuntimeError("Summary DF must include 'orig_rel_path' or (PatientFolder, StudyFolder).")

    # Natural sorting key for deterministic numbering
    def _nat_key(s: str) -> tuple:
        parts = re.split(r"(\d+)", str(s).lower())
        return tuple(int(x) if x.isdigit() else x for x in parts)

    # Deterministic patient IDs
    pf = df["PatientFolder"].astype(str)
    patients = sorted(pf.unique(), key=_nat_key)
    patient_map = {p: f"{prefix}{i:0{top_width}d}" for i, p in enumerate(patients, start=1)}
    df["cadfrail_id"] = pf.map(patient_map)

    # Deterministic within-patient scan rank → cadfrail_study_id
    df["_scan_rank"] = (
        df.groupby("PatientFolder")["StudyFolder"]
        .transform(lambda s: s.astype(str).map({k: i for i, k in enumerate(sorted(s.astype(str).unique(), key=_nat_key), start=1)}))
        .astype(int)
    )
    df["cadfrail_study_id"] = (
        df["cadfrail_id"] + "_" + child_label + df["_scan_rank"].astype(int).astype(str).str.zfill(child_width)
    )

    # New relative path
    df["new_rel_path"] = df["cadfrail_id"] + "/" + df["cadfrail_study_id"]

    # Cleanup
    df.drop(columns=["_scan_rank"], inplace=True)

    return df

def _validate_update_map(df: pd.DataFrame) -> None:
    """
    Basic checks: duplicates and empties in mapping columns.
    """
    required = {"orig_rel_path", "new_rel_path", "cadfrail_id", "cadfrail_study_id"}
    missing = required - set(df.columns)
    if missing:
        raise RuntimeError(f"Mapping DF missing columns: {sorted(missing)}")

    # Duplicates
    dups_new = df["new_rel_path"].duplicated(keep=False)
    dups_orig = df["orig_rel_path"].duplicated(keep=False)
    if dups_new.any():
        offenders = df.loc[dups_new, "new_rel_path"].unique().tolist()
        raise RuntimeError(f"Duplicate target folder names: {offenders}")
    if dups_orig.any():
        offenders = df.loc[dups_orig, "orig_rel_path"].unique().tolist()
        raise RuntimeError(f"Duplicate source folder rows: {offenders}")

    # Empties
    for col in ["orig_rel_path", "new_rel_path"]:
        if df[col].isna().any() or (df[col].astype(str).str.strip() == "").any():
            raise RuntimeError(f"Empty values in '{col}'.")


# Main function -------------------------------------------------------------
def build_dicom_manifest(
    source_dir: str | Path,
    manifest_csv: str | Path,
    *,
    prefix: str = "CadFrail_",
    top_width: int = 4,
    child_label: str = "S",
    child_width: int = 2,
) -> Path:
    """
    Scan the DICOM tree, derive a deterministic mapping (cadfrail_id / cadfrail_study_id),
    and write a single CSV manifest with both current and planned values.

    Output columns (per scan folder):
      - OrigPatientName, OrigStudyID, OrigAccessionNumber, StudyDescription,
        SliceThickness, SpacingBetweenSlices, Pitch, Kernel
      - OrigPatientFolder, OrigEventFolder, OrigRelPath, OrigAbsPath, OrigSourceRoot
      - NewPatientName, NewStudyID, NewAccessionNumber
      - NewPatientFolder, NewEventFolder, NewRelPath
    """
    # Resolve inputs/outputs
    src = _validate_src(source_dir)
    manifest_path = Path(manifest_csv).expanduser().resolve()
    _validate_dest(manifest_path.parent)

    # 1) Build the per-scan summary (current tags) and add orig_rel_path
    df_summary = _extract_dicom_summary(src)
    if "orig_rel_path" not in df_summary.columns:
        df_summary["orig_rel_path"] = (
            df_summary["PatientFolder"].astype(str) + "/" + df_summary["StudyFolder"].astype(str)
        )

    # 2) Deterministic mapping (new IDs/paths)
    df_map = _build_update_map(
        df_summary,
        prefix=prefix,
        top_width=top_width,
        child_label=child_label,
        child_width=child_width,
    )
    _validate_update_map(df_map)

    # 3) Assemble the manifest with Current* and New* columns
    cur_rel = df_summary["orig_rel_path"].astype(str)
    source_root_str = str(src.resolve())

    manifest = pd.DataFrame({
        # Current (from DICOM)
        "OrigPatientName":       df_summary["PatientName"],
        "OrigStudyID":           df_summary["StudyID"],
        "OrigAccessionNumber":   df_summary["AccessionNumber"],
        "StudyDescription":      df_summary["StudyDescription"],
        "SliceThickness":        df_summary["SliceThickness"],
        "SpacingBetweenSlices":  df_summary["SpacingBetweenSlices"],
        "Pitch":                 df_summary["Pitch"],
        "Kernel":                df_summary["Kernel"],

        # Identity (from folders)
        "OrigPatientFolder":     df_summary["PatientFolder"],
        "OrigEventFolder":       df_summary["StudyFolder"],

        # Current locations
        "OrigRelPath":           cur_rel,
        "OrigAbsPath":           cur_rel.apply(lambda s: str((src / s).resolve())),
        "OrigSourceRoot":        source_root_str,

        # Planned replacement tag values
        "ReplacementPatientName":        df_map["cadfrail_id"],
        "ReplacementStudyID":            df_map["cadfrail_id"],
        "ReplacementAccessionNumber":    df_map["cadfrail_study_id"],

        # Planned replacement folder names / path
        "ReplacementPatientFolder":      df_map["cadfrail_id"],
        "ReplacementEventFolder":        df_map["cadfrail_study_id"],
        "ReplacementRelPath":            df_map["new_rel_path"],
    })

    # 4) Write the single manifest CSV
    _save_to_csv(manifest.to_dict(orient="records"), manifest_path)
    return manifest_path

if __name__ == "__main__":
    # Set defaults
    PIPELINE_OUT         = _get_desktop() / "Pipeline_Output_Test"
    INPUT_DIR_DEFAULT    = PIPELINE_OUT / "Folders_Pruned"
    MANIFEST_CSV         = PIPELINE_OUT / "manifest.csv"
    PREFIX_DEFAULT       = "CadFrail_"
    TOP_WIDTH_DEFAULT    = 4
    CHILD_LABEL_DEFAULT  = "S"
    CHILD_WIDTH_DEFAULT  = 2

    # Run function
    build_dicom_manifest(
        source_dir=INPUT_DIR_DEFAULT,
        manifest_csv=MANIFEST_CSV,
        prefix=PREFIX_DEFAULT,
        top_width=TOP_WIDTH_DEFAULT,
        child_label=CHILD_LABEL_DEFAULT,
        child_width=CHILD_WIDTH_DEFAULT,
    )
