"""
Batch NIfTI Scans and Tag Manifest with Batch Labels
====================================================

Overview
--------
Split a NIfTI dataset into N balanced batches (Batch_01..Batch_N) and mirror each
scan folder into the corresponding batch subfolder. A scan is defined as the
top-two path components beneath `source_dir` that contain at least one `.nii` or
`.nii.gz` anywhere below (e.g., `PatientX/StudyY`). The script also updates an
existing `manifest.csv` by adding/overwriting a `Batch` column for each scan.

What it does
------------
1) Scans `source_dir` to discover unique `Patient/Scan` pairs containing NIfTI files.
2) Assigns each scan to a batch label in round-robin order: Batch_01..Batch_N.
3) Copies each scan folder to: `<dest_dir>/<Batch_xx>/<Patient>/<Scan>/`.
4) Opens `manifest_csv`, finds a best-match path column (one of
   `ReplacementRelPath`, `NewRelPath`, `OrigRelPath`), and writes the batch label
   into a `Batch` column for rows that match a discovered scan.

Inputs
------
- `source_dir`: Root of the NIfTI tree (must exist).
- `dest_dir`:   Output root for batched copies (its parent must exist).
- `batches`:    Integer ≥ 1; number of batches to create.
- `manifest_csv`: Path to an existing CSV manifest that contains at least one of:
  `ReplacementRelPath`, `NewRelPath`, or `OrigRelPath`.

Outputs
-------
- A batched copy of the scans under `dest_dir`, with empty batch folders created
  as needed (e.g., Batch_01..Batch_N).
- `manifest_csv` is updated in place with a `Batch` column (blank if a row cannot
  be matched to a discovered scan).

Batch assignment
----------------
Scans are assigned in stable, round-robin order after natural sorting
(e.g., `Scan2` precedes `Scan10`). This keeps batches roughly even without
requiring prior knowledge of dataset sizes.

Safety checks
-------------
- Validates source and destination parents.
- Prevents writing outputs inside the source tree (`_assert_safe_copy`).
- Creates the destination root if missing; raises if an existing non-directory path
  is encountered.

Typical usage
-------------
if __name__ == "__main__":
    PIPELINE_OUT       = _get_desktop() / "Pipeline_Output_Test"
    INPUT_DIR_DEFAULT  = PIPELINE_OUT / "NIfTI_Converted"
    OUTPUT_DIR_DEFAULT = PIPELINE_OUT / "Batched_Scans"
    MANIFEST_CSV       = PIPELINE_OUT / "manifest.csv"
    BATCH_DEFAULT      = 6

    batch_nifti_scans(
        source_dir=INPUT_DIR_DEFAULT,
        dest_dir=OUTPUT_DIR_DEFAULT,
        batches=BATCH_DEFAULT,
        manifest_csv=MANIFEST_CSV,
    )

Notes
-----
- Copying uses `shutil.copytree`; existing targets are skipped to allow safe re-runs.
- The manifest is matched via normalized POSIX-style relative paths; rows without a
  match retain an empty `Batch` value.
"""  

# Import modules ------------------------------------------------------------
import os
import re
import shutil
from pathlib import Path
from typing import Iterable, List
import pandas as pd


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

def _assert_safe_copy(src_dir: Path,
    dst_dir: Path,
    out_subdirs: Iterable[str] = ("Names_Updated", "Tags_Updated"),
    ) -> None:
    """
    Sanity-check that writing outputs will not recurse into the source.

    Rules enforced:
    - `src_dir` and `dst_dir` must be different paths.
    - `dst_dir` must NOT be inside `src_dir` (avoids copying into the source).
    - For each planned output subdirectory name in `out_subdirs`, assert that
      `<dst_dir>/<sub>` is NOT inside `src_dir`.

    Notes
    -----
    - It *is* allowed for `src_dir` to be inside `dst_dir` (common pipeline layout).
    - `out_subdirs` should contain names of the top-level folders you plan to
       create under `dst_dir` (e.g., `("NIfTI_Converted",)` or `(dest.name,)`).

    Parameters
    ----------
    src_dir : Path
        Resolved path to the source directory.
    dst_dir : Path
        Resolved path to the destination parent directory.
    out_subdirs : Iterable[str], optional
        Planned top-level output subfolder names under `dst_dir`.

    Raises
    ------
    RuntimeError
        If any of the safety checks fail.
    """
    src_dir = src_dir.resolve()
    dst_dir = dst_dir.resolve()

    # 1) Same path is never allowed
    if src_dir == dst_dir:
        raise RuntimeError("Input and output roots must be different.")

    # 2) Block dst inside src (dangerous)
    try:
        dst_dir.relative_to(src_dir)
        raise RuntimeError("Output root cannot be inside input.")
    except ValueError:
        pass  # ok

    # 3) Ensure planned outputs are NOT inside src
    for sub in out_subdirs:
        out_path = (dst_dir / sub).resolve()
        try:
            out_path.relative_to(src_dir)
            raise RuntimeError(
                f"Output folder '{sub}' would be inside the input. "
                "Choose a different destination_root."
            )
        except ValueError:
            pass  # ok

def _natural_key(s: str) -> tuple:
    """
    Produce a key for human-friendly sorting (e.g., 'Scan2' < 'Scan10').

    Splits on digit runs and converts them to integers so numeric order is preserved.
    Non-digit parts are lower-cased for case-insensitive ordering.
    """
    parts = re.split(r"(\d+)", s.lower())
    return tuple(int(x) if x.isdigit() else x for x in parts)

def _list_nifti_scans(nifti_root: Path) -> List[Path]:
    """
    Discover unique top-level scan folders under `nifti_root` (Patient/Scan).

    Walks the tree once; if any `.nii`/`.nii.gz` exists under a path,
    the top-two components (patient/scan) are recorded as a single scan entry.

    Returns
    -------
    list[Path]
        Sorted relative paths like `Patient/Scan` (no duplicates).
    """
    scans_set: set[Path] = set()

    for root, _dirs, files in os.walk(nifti_root):
        if not any(f.lower().endswith((".nii", ".nii.gz")) for f in files):
            continue

        rel = Path(root).relative_to(nifti_root)
        parts = rel.parts

        # Require at least Patient/Scan
        if len(parts) >= 2:
            top2 = Path(parts[0]) / parts[1]
            scans_set.add(top2)

    scans = sorted(scans_set, key=lambda p: _natural_key(str(p)))
    return scans

def _assign_batches(scans: List[Path], n_batches: int) -> list[tuple[Path, str]]:
    """
    Assign each scan to a batch label in round-robin order.

    Parameters
    ----------
    scans : list[Path]
        Relative scan paths (e.g., `Patient/Scan`).
    n_batches : int
        Number of batches (>= 1).

    Returns
    -------
    list[tuple[Path, str]]
        Pairs of (scan_path, "Batch_XX").

    Raises
    ------
    RuntimeError
        If `n_batches` < 1.
    """
    if n_batches < 1:
        raise RuntimeError("batches must be >= 1.")
    labels = [f"Batch_{i:02d}" for i in range(1, n_batches + 1)]
    assigned: list[tuple[Path, str]] = []
    for i, rel in enumerate(scans):
        batch = labels[i % n_batches]
        assigned.append((rel, batch))
    return assigned

def _norm_relpath_str(p: str | Path) -> str:
    """
    Normalize a relative path to a canonical POSIX-style string.

    - Accepts None/blank and returns an empty string.
    - Converts separators to `/` and strips leading/trailing slashes.

    Returns
    -------
    str
        Normalized relative path or '' if not provided.
    """
    if p is None:
        return ""
    s = str(p).strip()
    if not s:
        return ""
    return Path(s).as_posix().strip("/")


# Main function -------------------------------------------------------------
def batch_nifti_scans(
    source_dir: str | Path,
    dest_dir: str | Path,
    *,
    batches: int,
    manifest_csv: str | Path,
) -> Path:
    """
    Split NIfTI scans under `source_dir` into `batches` groups (Batch_01..Batch_N),
    copying each scan folder into:
        <dest_dir>/<Batch_xx>/<relative-scan-path>

    Then update `manifest_csv` in place by adding/overwriting a `Batch` column,
    matched via one of: ReplacementRelPath, NewRelPath, OrigRelPath.

    Returns the created/updated batched root (`dest_dir`).
    """
    # Validate inputs
    src_nifti = _validate_src(source_dir)
    dest = Path(dest_dir).expanduser().resolve()
    dest_parent = _validate_dest(dest.parent)

    # Safety: ensure planned output (dest.name) won't be inside 'src'
    _assert_safe_copy(src_nifti, dest_parent, out_subdirs=(dest.name,))

    # Create the batched root
    if dest.exists() and not dest.is_dir():
        raise RuntimeError(f"Destination exists and is not a directory: {dest}")
    dest.mkdir(parents=True, exist_ok=True)

    # Discover scans and assign batches
    scans = _list_nifti_scans(src_nifti)
    assignments = _assign_batches(scans, batches)

    # Create all batch folders up-front (so empty batches exist)
    labels = [f"Batch_{i:02d}" for i in range(1, batches + 1)]
    for label in labels:
        (dest / label).mkdir(parents=True, exist_ok=True)

    # Copy scans into their batch folders
    for rel, label in assignments:
        src_dir = src_nifti / rel
        dst_dir = dest / label / rel
        try:
            dst_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(src_dir, dst_dir, dirs_exist_ok=False)
        except FileExistsError:
            # already copied (re-run), skip
            pass
        except Exception:
            # skip problematic scan and continue
            pass

    # --- Update manifest.csv with Batch column (overwrite) ----------------
    manifest_path = Path(manifest_csv).expanduser().resolve()
    if not manifest_path.exists():
        raise RuntimeError(f"Manifest not found: {manifest_path}")

    mf = pd.read_csv(manifest_path, dtype=str).fillna("")

    # Build rel_path -> batch mapping from current assignments
    batch_map = {_norm_relpath_str(rel): label for rel, label in assignments}

    # Choose best join column in manifest
    candidate_cols = ["ReplacementRelPath", "NewRelPath", "OrigRelPath"]
    join_col = next((c for c in candidate_cols if c in mf.columns), None)
    if join_col is None:
        raise RuntimeError(
            "manifest.csv must contain one of: ReplacementRelPath, NewRelPath, OrigRelPath"
        )

    # Normalize and map to batch; overwrite (or create) Batch column
    mf["_rel_norm"] = mf[join_col].map(_norm_relpath_str)
    mf["Batch"] = mf["_rel_norm"].map(lambda s: batch_map.get(s, ""))  # empty if no match
    mf.drop(columns=["_rel_norm"], inplace=True)

    # Save manifest back to disk
    mf.to_csv(manifest_path, index=False)

    return dest

if __name__ == "__main__":
    # Set defaults
    PIPELINE_OUT       = _get_desktop() / "Pipeline_Output_Test"
    INPUT_DIR_DEFAULT  = PIPELINE_OUT / "NIfTI_Converted"
    OUTPUT_DIR_DEFAULT = PIPELINE_OUT / "Batched_Scans"
    MANIFEST_CSV       = PIPELINE_OUT / "manifest.csv"
    BATCH_DEFAULT      = 6

    # Run function ----------------------------------------------------------
    batch_nifti_scans(
        source_dir=INPUT_DIR_DEFAULT,
        dest_dir=OUTPUT_DIR_DEFAULT,
        batches=BATCH_DEFAULT,
        manifest_csv=MANIFEST_CSV,
    )
