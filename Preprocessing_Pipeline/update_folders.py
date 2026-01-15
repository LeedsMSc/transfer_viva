"""
Update Folder Structure from Manifest
====================================

Overview
--------
This script recreates a curated copy of a medical imaging folder tree using a CSV
*manifest* that maps each original scan folder to a new target location. It copies
directories and files only.

For each row in the manifest:

    Copy from:  <source_dir>/<OrigRelPath>
    To:         <dest_dir>/<ReplacementRelPath>

Where `<OrigRelPath>` and `<ReplacementRelPath>` are relative paths of the form
`PatientFolder/StudyFolder`.

What it does
------------
- Validates input/output locations and guards against writing into the source tree.
- Creates a fresh destination root and populates it with only the scan folders
  referenced by the manifest.
- Optionally copies **shallow (top-level) files** that sit directly under each
  patient folder and the source root into their corresponding new roots
  (`include_root_files=True`).

Manifest format (required columns)
----------------------------------
- `OrigRelPath`            e.g. "John_Doe/CT_Arterial"
- `ReplacementRelPath`     e.g. "CadFrail_0001/CadFrail_0001_S01"

Notes & behavior
----------------
- The destination root must not already exist (to avoid mixing old/new runs).
- The script checks for duplicate `ReplacementRelPath` targets and fails early
  if any are found.
- Missing source folders listed in the manifest are skipped silently.
- Copying is directory-based (`shutil.copytree`); problematic folders are skipped.
- When `include_root_files=True`, shallow files are copied:
    * from each original patient root → its new patient root (first path segment),
    * from the source root → the destination root.

Typical usage
-------------
As a script with defaults:

    if __name__ == "__main__":
        PIPELINE_OUT          = _get_desktop() / "Pipeline_Output_Test"
        SOURCE_DIR_DEFAULT    = PIPELINE_OUT / "Tags_Updated"
        DEST_DIR_DEFAULT      = PIPELINE_OUT / "Folders_Updated"
        MANIFEST_CSV_DEFAULT  = PIPELINE_OUT / "manifest.csv"
        INCLUDE_ROOT_FILES    = True

        update_folders_from_manifest(
            source_dir=SOURCE_DIR_DEFAULT,
            dest_dir=DEST_DIR_DEFAULT,
            manifest_csv=MANIFEST_CSV_DEFAULT,
            include_root_files=INCLUDE_ROOT_FILES,
        )
"""

# Import modules ------------------------------------------------------------
import os
import shutil
from pathlib import Path
from typing import Iterable
import pandas as pd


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

def _copy_shallow_files(src_dir: Path, dst_dir: Path) -> None:
    """
    Copy only files directly under src_dir into dst_dir (non-recursive).
    """
    if not src_dir.is_dir():
        return
    try:
        with os.scandir(src_dir) as it:
            for entry in it:
                if entry.is_file(follow_symlinks=False):
                    dst_file = dst_dir / entry.name
                    dst_file.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(entry.path, dst_file)
    except Exception:
        # best-effort; skip errors on individual files
        pass


# Main function -------------------------------------------------------------
def update_folders_from_manifest(
    source_dir: str | Path,
    dest_dir: str | Path,
    manifest_csv: str | Path,
    *,
    include_root_files: bool = True,
) -> Path:
    """
    Rename/copy folder structure based on a precomputed manifest.

    Reads `manifest_csv` (one row per scan folder) and for each row:
      - Copies from:  <source_dir>/<OrigRelPath>
      - To:           <dest_dir>/<ReplacementRelPath>

    Notes
    -----
    - This script does NOT modify DICOM tags (that’s the other script).
    - It mirrors only the scan folders listed in the manifest.
    - If `include_root_files` is True, it also copies:
        * Shallow files from each original patient root into the new patient root
        * Shallow files from the source root into the destination root

    Manifest requirements
    ---------------------
      OrigRelPath
      ReplacementRelPath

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

    # Safety: ensure we're not writing into src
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

    required_cols = {"OrigRelPath", "ReplacementRelPath"}
    missing = required_cols - set(mf.columns)
    if missing:
        raise RuntimeError(f"Manifest missing required columns: {sorted(missing)}")

    # Build mapping and basic duplicate checks
    pairs: list[tuple[Path, Path]] = []
    for _, row in mf.iterrows():
        orig_rel = Path(str(row["OrigRelPath"]).strip())
        repl_rel = Path(str(row["ReplacementRelPath"]).strip())
        if str(orig_rel) == "" or str(repl_rel) == "":
            # skip blank row(s)
            continue
        pairs.append((orig_rel, repl_rel))

    if not pairs:
        raise RuntimeError("No valid (OrigRelPath, ReplacementRelPath) rows found in manifest.")

    # Optional: detect duplicate targets to avoid collisions
    targets = [p[1].as_posix() for p in pairs]
    dup_targets = pd.Series(targets).duplicated(keep=False)
    if dup_targets.any():
        # list duplicates
        dup_vals = sorted(set(pd.Series(targets)[dup_targets].tolist()))
        raise RuntimeError(f"Duplicate ReplacementRelPath targets in manifest: {dup_vals}")

    # Copy each scan folder according to the mapping
    for orig_rel, repl_rel in pairs:
        src_scan_dir = src / orig_rel
        dst_scan_dir = dest / repl_rel
        if not src_scan_dir.is_dir():
            # Skip silently if input missing; caller can diff manifest later
            continue
        try:
            dst_scan_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_scan_dir, dst_scan_dir, dirs_exist_ok=False)
        except FileExistsError:
            # Shouldn't happen since dest root was fresh; skip just in case
            pass
        except Exception:
            # Best-effort: skip problematic folders
            pass

    # Optionally copy shallow files from patient roots and src root
    if include_root_files:
        # Map old patient -> new patient using the first row seen for each patient
        # (Patient root = first path segment)
        patient_map = {}
        for orig_rel, repl_rel in pairs:
            try:
                old_patient = orig_rel.parts[0]
                new_patient = repl_rel.parts[0]
            except IndexError:
                continue
            patient_map.setdefault(old_patient, new_patient)

        # Copy shallow files from each original patient root → new patient root
        for old_patient, new_patient in patient_map.items():
            _copy_shallow_files(src / old_patient, dest / new_patient)

        # Copy shallow files from source root → dest root
        _copy_shallow_files(src, dest)

    return dest


# __main__ ------------------------------------------------------------------
if __name__ == "__main__":
    # Set defaults
    PIPELINE_OUT          = _get_desktop() / "Pipeline_Output_Test"
    SOURCE_DIR_DEFAULT    = PIPELINE_OUT / "Tags_Updated"
    DEST_DIR_DEFAULT      = PIPELINE_OUT / "Folders_Updated"
    MANIFEST_CSV_DEFAULT  = PIPELINE_OUT / "manifest.csv"
    INCLUDE_ROOT_FILES    = True

    # Run function
    update_folders_from_manifest(
        source_dir=SOURCE_DIR_DEFAULT,
        dest_dir=DEST_DIR_DEFAULT,
        manifest_csv=MANIFEST_CSV_DEFAULT,
        include_root_files=INCLUDE_ROOT_FILES,
    )
