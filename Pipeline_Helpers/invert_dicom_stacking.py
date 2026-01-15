"""
Invert DICOM Stacks (Head-Up IPP Rewriter)
==========================================

Purpose
-------
For each DICOM *series* found directly under a source directory tree, create a
copy whose slices have monotonically increasing Image Position (Patient) (IPP)
along the physical slice axis (inferior → superior). The adjusted series are
written to a mirrored tree under a destination directory, with each series
folder name suffixed (default: "_SI_Fixed").

What it does
------------
- Detects folders that contain at least one readable DICOM.
- Loads a single dominant SeriesInstanceUID per folder.
- Computes the image-plane normal from ImageOrientationPatient (IOP) and
  projects ImagePositionPatient (IPP) onto this normal to get per-slice order.
- Sorts slices by this projection and rewrites:
  - `ImagePositionPatient` (enforced increasing)
  - `InstanceNumber` (1..N)
  - `SpacingBetweenSlices` (median |ΔZ|)
  - `SliceLocation` (aligned with the new IPP Z)
- Ensures a minimal, valid File Meta header before saving.

Key functions
-------------
- `_folder_has_dicom(dir)`: Heuristic probe for DICOM-containing folders.
- `_load_series(dir)`: Reads slices with IPP/IOP/PixelData; keeps the dominant series.
- `_sort_by_physical_z(items)`: Sorts by projection onto the image normal.
- `_median_abs_dz(sorted_items)`: Median absolute inter-slice spacing.
- `_rewrite_ipp_headup(sorted_items, dz_abs, out_dir)`: Writes adjusted copies.
- `invert_dicom_stack(source_dir, destination_dir, *, out_suffix)`: Orchestrates the walk,
  safety checks, and writing of adjusted series under the destination tree.

Safety & validation
-------------------
- `_validate_src` and `_validate_dest` ensure the source exists and the destination
  parent exists.
- If the destination is outside the source tree, `_assert_safe_copy` checks that
  planned outputs cannot recurse into the source.
- If the destination is *inside* the source, the traversal skips already-written
  output paths to avoid self-processing.

Inputs / Outputs
----------------
Input:
  - `source_dir`: Root directory containing series folders (recursive walk).
  - DICOM slices with usable IOP/IPP/PixelData.

Output:
  - Mirrored directory tree under `destination_dir`, with each series folder suffixed
    by `out_suffix` (default "_SI_Fixed") and slices rewritten as above.

Limitations
-----------
- Assumes each processed folder contains one dominant series; mixed-series folders
  are reduced to the most frequent SeriesInstanceUID.
- Leaves non-DICOM files untouched (only DICOM slices are rewritten).
- Uses median spacing; does not attempt full geometric validation beyond IOP/IPP.

Typical usage
-------------
if __name__ == "__main__":
    SOURCE_DIR_DEFAULT = _get_desktop() / "Pipeline_Helpers" / "Inverted_Cases"
    DEST_DIR_DEFAULT   = SOURCE_DIR_DEFAULT / "SI_Fixed"
    invert_dicom_stack(SOURCE_DIR_DEFAULT, DEST_DIR_DEFAULT, out_suffix="_SI_Fixed")
"""

# Import modules ------------------------------------------------------------
import os
from collections import Counter
from pathlib import Path
from typing import Iterable
import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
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


# Primary functions ----------------------------------------------------------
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

def _folder_has_dicom(dir_path: Path) -> bool:
    """
    Heuristically detect whether a directory contains at least one DICOM file.

    Strategy (fast → robust):
    1) Preamble probe: open each regular file and check for 'DICM' at byte 128..131.
    2) If that fails, try a lightweight `pydicom.dcmread(..., stop_before_pixels=True)`.

    Notes
    -----
    - This checks only the immediate files in `dir_path` (does not recurse).
    - Returns False on any I/O errors or if no files look like DICOM.
    - May produce false negatives for certain non-standard DICOMs that lack the preamble,
      but the pydicom header probe usually catches those.

    Parameters
    ----------
    dir_path : Path
        Directory to inspect.

    Returns
    -------
    bool
        True if a plausible DICOM file is found; False otherwise.
    """
    try:
        with os.scandir(dir_path) as it:
            for e in it:
                if not e.is_file(follow_symlinks=False):
                    continue
                f = Path(e.path)

                # Fast preamble check (most DICOM files have 'DICM' at byte 128..131)
                try:
                    with f.open("rb") as fh:
                        fh.seek(128)
                        if fh.read(4) == b"DICM":
                            return True
                except Exception:
                    pass

                # Fallback: try reading only the header
                try:
                    pydicom.dcmread(f, stop_before_pixels=True, force=False)
                    return True
                except InvalidDicomError:
                    continue
                except Exception:
                    continue
    except Exception:
        return False
    return False

def _ensure_file_meta(ds: Dataset) -> None:
    """
    Ensure the dataset has a minimally valid and consistent File Meta header.

    Populates or preserves:
    - MediaStorageSOPClassUID / MediaStorageSOPInstanceUID (from ds.SOPClassUID/SOPInstanceUID)
    - TransferSyntaxUID (inferred from dataset endianness and VR)
    - ImplementationClassUID / ImplementationVersionName (fallbacks to pydicom defaults)

    Parameters
    ----------
    ds : pydicom.dataset.Dataset
        Dataset to augment with a `file_meta` header if needed.
    """
    fm = getattr(ds, "file_meta", None) or FileMetaDataset()
    if hasattr(ds, "SOPClassUID") and not getattr(fm, "MediaStorageSOPClassUID", None):
        fm.MediaStorageSOPClassUID = ds.SOPClassUID
    if hasattr(ds, "SOPInstanceUID") and not getattr(fm, "MediaStorageSOPInstanceUID", None):
        fm.MediaStorageSOPInstanceUID = ds.SOPInstanceUID

    if not getattr(fm, "TransferSyntaxUID", None):
        from pydicom.uid import (
            ImplicitVRLittleEndian,
            ExplicitVRLittleEndian,
            ExplicitVRBigEndian,
        )
        if ds.is_little_endian:
            fm.TransferSyntaxUID = ImplicitVRLittleEndian if ds.is_implicit_VR else ExplicitVRLittleEndian
        else:
            fm.TransferSyntaxUID = ExplicitVRBigEndian

    if not getattr(fm, "ImplementationClassUID", None):
        fm.ImplementationClassUID = pydicom.uid.PYDICOM_IMPLEMENTATION_UID
    if not getattr(fm, "ImplementationVersionName", None):
        fm.ImplementationVersionName = f"PYDICOM_{pydicom.__version__.replace('.', '')[:16]}"
    ds.file_meta = fm

def _load_series(series_dir: Path) -> list[tuple[Path, Dataset]]:
    """
    Load DICOM files from a *single series* directory suitable for slice reindexing.

    Selection criteria per file:
    - Must read without errors (force=True is allowed)
    - Must contain ImagePositionPatient, ImageOrientationPatient, and PixelData

    If multiple SeriesInstanceUIDs are present, the function keeps only the
    majority (most frequent) SeriesInstanceUID.

    Parameters
    ----------
    series_dir : Path
        Directory containing DICOM instances for a candidate series.

    Returns
    -------
    list[tuple[Path, Dataset]]
        List of (file_path, dataset) pairs that passed the filters,
        possibly restricted to the dominant SeriesInstanceUID.
    """
    items: list[tuple[Path, Dataset]] = []
    try:
        with os.scandir(series_dir) as it:
            for e in it:
                if not e.is_file(follow_symlinks=False):
                    continue
                p = Path(e.path)
                try:
                    ds = pydicom.dcmread(str(p), stop_before_pixels=False, force=True)
                    if "ImagePositionPatient" in ds and "ImageOrientationPatient" in ds and "PixelData" in ds:
                        items.append((p, ds))
                except Exception:
                    continue
    except Exception:
        return []

    if not items:
        return []

    uids = [getattr(ds, "SeriesInstanceUID", None) for _, ds in items if "SeriesInstanceUID" in ds]
    if uids:
        keep = Counter(uids).most_common(1)[0][0]
        items = [(p, ds) for p, ds in items if getattr(ds, "SeriesInstanceUID", None) == keep]
    return items

def _sort_by_physical_z(
    items: list[tuple[Path, Dataset]]
) -> tuple[list[tuple[float, Path, Dataset, np.ndarray]], np.ndarray]:
    """
    Sort slices by physical position along the image normal.

    Computes the image-plane normal (row × col) from ImageOrientationPatient of the
    first dataset, projects each slice's ImagePositionPatient onto that normal, and
    sorts ascending by that projection.

    Parameters
    ----------
    items : list[tuple[Path, Dataset]]
        Sequence of (file_path, dataset) pairs for one series.

    Returns
    -------
    tuple
        (sorted_items, normal), where:
          - sorted_items : list of (zproj, file_path, dataset, ipp_array)
                           with ascending zproj
          - normal       : np.ndarray of shape (3,), the unitless image normal
    """
    ref = items[0][1]
    iop = np.asarray(ref.ImageOrientationPatient, float)
    row, col = iop[:3], iop[3:]
    nrm = np.cross(row, col)

    keyed: list[tuple[float, Path, Dataset, np.ndarray]] = []
    for p, ds in items:
        ipp = np.asarray(ds.ImagePositionPatient, float)
        zproj = float(np.dot(ipp, nrm))
        keyed.append((zproj, p, ds, ipp))

    keyed.sort(key=lambda t: t[0])
    return keyed, nrm

def _median_abs_dz(sorted_items: list[tuple[float, Path, Dataset, np.ndarray]]) -> float:
    """
    Estimate absolute slice spacing along the normal via the median Δ(zproj).

    Parameters
    ----------
    sorted_items : list[tuple[float, Path, Dataset, np.ndarray]]
        Output of `_sort_by_physical_z` (ascending by projection value).

    Returns
    -------
    float
        Median absolute inter-slice distance in the projection space.
        Falls back to 1.0 if fewer than two slices or zero spacing detected.
    """
    zs = [z for z, *_ in sorted_items]
    if len(zs) < 2:
        return 1.0
    dz = float(np.median(np.diff(zs)))
    return abs(dz) if dz != 0 else 1.0

def _rewrite_ipp_headup(
    sorted_items: list[tuple[float, Path, Dataset, np.ndarray]],
    dz_abs: float,
    out_dir: Path,
) -> int:
    """
    Rewrite ImagePositionPatient to enforce monotonically increasing head-up order.

    Uses the inferior-most slice as the reference (first element of `sorted_items`),
    keeps x/y coordinates fixed, and increments z by `dz_abs` per slice. Also updates:
      - InstanceNumber (1..N)
      - SpacingBetweenSlices (string DS)
      - SliceLocation (string DS)

    Writes modified copies to `out_dir`, preserving original filenames.

    Parameters
    ----------
    sorted_items : list[tuple[float, Path, Dataset, np.ndarray]]
        Output from `_sort_by_physical_z`, in ascending order.
    dz_abs : float
        Absolute spacing to apply between consecutive slices.
    out_dir : Path
        Destination directory for the rewritten DICOM instances.

    Returns
    -------
    int
        Number of slices successfully written.
    """
    _, _, _, ipp0 = sorted_items[0]
    x0, y0, z0 = float(ipp0[0]), float(ipp0[1]), float(ipp0[2])

    wrote = 0
    for k, (_zproj, src_path, ds, _ipp_old) in enumerate(sorted_items, start=1):
        try:
            new_ipp_z = z0 + (k - 1) * dz_abs
            ds.ImagePositionPatient = [f"{x0:.6f}", f"{y0:.6f}", f"{new_ipp_z:.6f}"]
            ds.InstanceNumber = int(k)
            ds.SpacingBetweenSlices = f"{dz_abs:.6f}"
            ds.SliceLocation = f"{new_ipp_z:.6f}"
            _ensure_file_meta(ds)

            dst = out_dir / src_path.name
            dst.parent.mkdir(parents=True, exist_ok=True)
            ds.save_as(str(dst), write_like_original=True)
            wrote += 1
        except Exception:
            continue
    return wrote


# Main function -------------------------------------------------------------
def invert_dicom_stack(
    source_dir: str | Path,
    destination_dir: str | Path,
    *,
    out_suffix: str = "_SI_Fixed",
) -> Path:
    """
    Rewrite each DICOM series in `source_dir` so that slice coordinates (IPP)
    increase monotonically inferior→superior, and write adjusted copies to a
    mirrored tree under `destination_dir`, with each series folder name suffixed
    by `out_suffix`.

    Returns
    -------
    Path
        The resolved `destination_dir`.
    """
    src = _validate_src(source_dir)
    dst = Path(destination_dir).expanduser().resolve()
    _validate_dest(dst.parent)
    dst.mkdir(parents=True, exist_ok=True)

    writing_inside_source = False
    try:
        dst.relative_to(src)
        writing_inside_source = True
    except ValueError:
        writing_inside_source = False

    if not writing_inside_source:
        _assert_safe_copy(src_dir=src, dst_dir=dst.parent, out_subdirs=(dst.name,))

    for root, _dirs, _files in os.walk(src):
        root_path = Path(root)

        if writing_inside_source:
            try:
                root_path.relative_to(dst)
                continue
            except ValueError:
                pass

        if not _folder_has_dicom(root_path):
            continue

        items = _load_series(root_path)
        if not items:
            continue

        sorted_items, _ = _sort_by_physical_z(items)
        dz_abs = _median_abs_dz(sorted_items)

        rel = root_path.relative_to(src)
        out_dir = dst / rel.parent / f"{rel.name}{out_suffix}"

        wrote = _rewrite_ipp_headup(sorted_items, dz_abs, out_dir)
        if wrote == 0:
            try:
                if out_dir.exists() and not any(out_dir.iterdir()):
                    out_dir.rmdir()
            except Exception:
                pass

    return dst

if __name__ == "__main__":
    # Set defaults
    SOURCE_DIR_DEFAULT = _get_desktop() / "Pipeline_Helpers" / "Inverted_Cases"
    DEST_DIR_DEFAULT = SOURCE_DIR_DEFAULT / "SI_Fixed"
    OUT_SUFFIX_DEFAULT = "_SI_Fixed"

    # Run function
    invert_dicom_stack(
        source_dir=SOURCE_DIR_DEFAULT,
        destination_dir=DEST_DIR_DEFAULT,
        out_suffix=OUT_SUFFIX_DEFAULT,
    )
