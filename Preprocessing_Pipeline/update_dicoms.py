"""
Update DICOM Tags from a Manifest 
==================================

Overview
--------
Given:
  1) a source DICOM folder tree organized as
         <source_dir>/<PatientFolder>/<StudyFolder>/...files...
  2) a CSV manifest describing *per-scan* (per StudyFolder) replacements

…this script creates a *new* mirrored tree under `<dest_dir>` and, for every
DICOM file, overwrites a small set of tags using the replacement values from
the manifest. Non-DICOM files are copied verbatim.

What changes
------------
Per manifest row (one row per scan folder):
- Reads from:  `<source_dir>/<OrigRelPath>`
- Writes to:   `<dest_dir>/<OrigRelPath>`  (same relative structure)
- Overwrites DICOM tags:
    PatientName     ← ReplacementPatientName
    StudyID         ← ReplacementStudyID
    AccessionNumber ← ReplacementAccessionNumber

Manifest requirements
---------------------
The CSV must contain these columns:
- `OrigRelPath`
- `ReplacementRelPath`                (not used for the folder layout here, but validated)
- `ReplacementPatientName`
- `ReplacementStudyID`
- `ReplacementAccessionNumber`

Safety & behavior
-----------------
- Validates that `source_dir` exists and is a directory.
- Validates that the parent of `dest_dir` exists, then creates `dest_dir`.
- Refuses to proceed if `dest_dir` already exists (prevents blending runs).
- Guards against writing outputs *inside* the source tree (`_assert_safe_copy`).
- For each file under a matching scan folder:
  - If it is a readable DICOM, the 3 tags are overwritten and the file is saved.
  - If it is not a DICOM, it is copied byte-for-byte.
  - On unexpected per-file errors, falls back to copying the original file to
    preserve the mirrored structure.

Typical usage
-------------
As a script with defaults:

    if __name__ == "__main__":
        PIPELINE_OUT         = _get_desktop() / "Pipeline_Output_Test"
        SOURCE_DIR_DEFAULT   = PIPELINE_OUT / "Folders_Pruned"
        DEST_DIR_DEFAULT     = PIPELINE_OUT / "Tags_Updated"
        MANIFEST_CSV_DEFAULT = PIPELINE_OUT / "manifest.csv"

        update_dicoms_from_manifest(
            source_dir=SOURCE_DIR_DEFAULT,
            dest_dir=DEST_DIR_DEFAULT,
            manifest_csv=MANIFEST_CSV_DEFAULT,
        )

Notes
-----
- Only the three listed tags are modified.
- The output folder structure mirrors the *original* relative paths, not the
  `ReplacementRelPath`. That column is still validated for completeness.
- The script uses `pydicom` header I/O; pixel data is preserved as-is.
"""

# Import modules ------------------------------------------------------------
import os
import shutil
from pathlib import Path
from typing import Iterable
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

def _assert_safe_copy(
    src_dir: Path,
    dst_dir: Path,
    *,
    out_subdirs: Iterable[str] = ("Folders_Pruned",),
    ) -> None:
    """
    Validate that writing outputs under `dst_dir` will not recurse into `src_dir`.

    This protects you from accidentally copying a tree into itself (directly or via a
    subfolder) which can create infinite recursion or exponential growth.

    Checks performed
    ----------------
    1) `src_dir` and `dst_dir` are different absolute paths.
    2) `dst_dir` is NOT located inside `src_dir`.
    3) For each name in `out_subdirs`, the planned output folder
       `dst_dir/<name>` is NOT located inside `src_dir`.

    Parameters
    ----------
    src_dir : Path
        Resolved (absolute) path to the source directory.
    dst_dir : Path
        Resolved (absolute) path to the destination *parent* directory.
    out_subdirs : Iterable[str], optional
        Names of top-level folders you intend to create under `dst_dir`
        (e.g. `("Folders_Pruned",)` or `(dest.name,)`). These are probed to
        ensure none would land inside `src_dir`.

    Raises
    ------
    RuntimeError
        If any of the safety checks fail.

    Examples
    --------
    >>> _assert_safe_copy(Path("/data/in"), Path("/data/out"),
    ...                   out_subdirs=("Folders_Pruned",))
    # OK

    >>> _assert_safe_copy(Path("/data/in"), Path("/data/in"))
    RuntimeError: Input and output roots must be different.

    >>> _assert_safe_copy(Path("/data/in"), Path("/data/in/sub"))
    RuntimeError: Output root cannot be inside input.
    """
    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()

    if src_dir == dst_dir:
        raise RuntimeError("Input and output roots must be different.")

    try:
        dst_dir.relative_to(src_dir)
        raise RuntimeError("Output root cannot be inside input.")
    except ValueError:
        pass  # ok

    for sub in out_subdirs:
        out_path = (dst_dir / sub).resolve()
        try:
            out_path.relative_to(src_dir)
            raise RuntimeError(
                f"Output folder '{sub}' would be inside the input. Choose a different dest_root."
            )
        except ValueError:
            pass  # ok

def _iter_files(root: Path):
    """
    Yield all regular files under `root` (recursive), breadth-agnostic.
    """
    stack = [root]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as it:
                for e in it:
                    if e.is_dir(follow_symlinks=False):
                        stack.append(Path(e.path))
                    elif e.is_file(follow_symlinks=False):
                        yield Path(e.path)
        except Exception:
            continue


# Main function -------------------------------------------------------------
def update_dicoms_from_manifest(
    source_dir: str | Path,
    dest_dir: str | Path,
    manifest_csv: str | Path,
    ) -> Path:
    """
    Update DICOM tags using a precomputed manifest.

    Reads `manifest_csv` (one row per scan folder) and for each row:
      - Reads from:  <source_dir>/<OrigRelPath>
      - Writes to:   <dest_dir>/<ReplacementRelPath>
      - Overwrites DICOM tags:
          PatientName          ← ReplacementPatientName
          StudyID              ← ReplacementStudyID
          AccessionNumber      ← ReplacementAccessionNumber
      - Non-DICOM files are copied verbatim.

    Requirements (manifest columns)
    --------------------------------
      OrigRelPath
      ReplacementRelPath
      ReplacementPatientName
      ReplacementStudyID
      ReplacementAccessionNumber

    Returns
    -------
    Path
        The created `dest_dir`.
    """
    # Resolve inputs
    src = _validate_src(source_dir)
    dest = Path(dest_dir).expanduser().resolve()
    manifest_path = Path(manifest_csv).expanduser().resolve()
    _validate_dest(manifest_path.parent)
    _validate_dest(dest.parent)

    # Safety: ensure we're not writing into src (and reserved subfolder)
    _assert_safe_copy(src, dest.parent, out_subdirs=(dest.name,))

    # Fail early if target tree already exists (avoid blending runs)
    if dest.exists():
        raise RuntimeError(f"Destination already exists (remove first): {dest}")
    dest.mkdir(parents=True, exist_ok=False)

    # Load and validate manifest
    try:
        mf = pd.read_csv(manifest_path, dtype=str).fillna("")
    except Exception as e:
        raise RuntimeError(f"Failed to read manifest: {manifest_path} ({e})")

    required_cols = {
        "OrigRelPath",
        "ReplacementRelPath",
        "ReplacementPatientName",
        "ReplacementStudyID",
        "ReplacementAccessionNumber",
    }
    missing = required_cols - set(mf.columns)
    if missing:
        raise RuntimeError(f"Manifest missing required columns: {sorted(missing)}")

    # Ensure replacement values are present (non-empty) for all rows
    empty_mask = (
        (mf["ReplacementPatientName"].astype(str).str.strip() == "") |
        (mf["ReplacementStudyID"].astype(str).str.strip() == "") |
        (mf["ReplacementAccessionNumber"].astype(str).str.strip() == "")
    )
    if empty_mask.any():
        idx = mf.index[empty_mask].tolist()
        raise RuntimeError(
            f"Manifest has empty replacement values in rows: {idx}. "
            "Fill ReplacementPatientName/StudyID/AccessionNumber before running."
        )

    # Process each scan row
    for _, row in mf.iterrows():
        orig_rel = Path(row["OrigRelPath"])
        new_patient = str(row["ReplacementPatientName"])
        new_study = str(row["ReplacementStudyID"])
        new_accession = str(row["ReplacementAccessionNumber"])

        src_scan_dir = src / orig_rel
        if not src_scan_dir.is_dir():
            # Skip silently – the row may be stale; caller can diff manifest later
            continue

        for sfile in _iter_files(src_scan_dir):
            # Write updated DICOMs into the SAME relative layout (under dest)
            out_dir = dest / orig_rel / sfile.parent.relative_to(src_scan_dir)
            dfile = out_dir / sfile.name
            try:
                ds = pydicom.dcmread(sfile, defer_size="64 KB", force=False)
                # Overwrite the three standard tags
                setattr(ds, "PatientName", new_patient)
                setattr(ds, "StudyID", new_study)
                setattr(ds, "AccessionNumber", new_accession)
                dfile.parent.mkdir(parents=True, exist_ok=True)
                ds.save_as(dfile, enforce_file_format=True)
            except InvalidDicomError:
                # Not a DICOM – copy as-is
                dfile.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sfile, dfile)
            except Exception:
                # On any other error, fall back to raw copy so the tree is still mirrored
                dfile.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(sfile, dfile)

    return dest

if __name__ == "__main__":
    # Set defaults
    PIPELINE_OUT          = _get_desktop() / "Pipeline_Output_Test"
    SOURCE_DIR_DEFAULT    = PIPELINE_OUT / "Folders_Pruned"
    DEST_DIR_DEFAULT      = PIPELINE_OUT / "Tags_Updated"
    MANIFEST_CSV_DEFAULT  = PIPELINE_OUT / "manifest.csv"

    # Run function
    update_dicoms_from_manifest(
        source_dir=SOURCE_DIR_DEFAULT,
        dest_dir=DEST_DIR_DEFAULT,
        manifest_csv=MANIFEST_CSV_DEFAULT,
    )
