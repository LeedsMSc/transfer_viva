"""
DICOM → NIfTI Batch Converter (dcm2niix wrapper)
================================================

Purpose
-------
Recursively traverse a DICOM directory tree, detect subfolders that contain
DICOM files, and convert each such folder to NIfTI using **dcm2niix**. The
original folder hierarchy is mirrored under the chosen output root.

Highlights
----------
- Robust DICOM folder detection (header/preamble probe).
- Safe output placement checks to avoid writing back into the input tree.
- Automatic discovery of the dcm2niix executable across common install locations.
- Per-folder conversion with configurable filename pattern and compression.

Key Safety & Validation
-----------------------
- `_validate_src(source_dir)` ensures the input exists and is a directory.
- `_validate_dest(dest_dir.parent)` ensures the output parent exists.
- `_assert_safe_copy(src, dest_parent, out_subdirs=(dest.name,))` prevents
  accidental recursion (e.g., output inside source).
- Creates `dest_dir` if missing; refuses to use it if it exists as a *file*.

Conversion Options
------------------
- `dcm2niix` (str): Path to the dcm2niix executable. If set to "dcm2niix"
  (default), the script searches PATH, the active environment, and common install
  locations (Windows).
- `fname_pattern` (str): dcm2niix -f pattern (default: "%p_%s").
- `keep_json` (bool): Keep JSON sidecars (dcm2niix -b). Default: True.
- `gzip` (bool): GZip NIfTI output (dcm2niix -z). Default: True.
- `no_acq_append` (bool): Disable appending acquisition number (dcm2niix -ba n).
  Default: True.

Folder Detection
----------------
Each directory encountered is considered a “DICOM folder” if it contains at
least one file that either:
- passes a quick preamble check ("DICM" at byte 128), or
- can be header-read by pydicom (`stop_before_pixels=True`).

Outputs
-------
- A mirrored folder structure rooted at `dest_dir`.
- For each DICOM folder, dcm2niix writes NIfTI (.nii[.gz]) and optional .json.

Example
-------
if __name__ == "__main__":
    SOURCE_DIR_DEFAULT = _get_desktop() / "Pipeline_Helpers" / "Inverted_Cases" / "SI_Fixed"
    DEST_DIR_DEFAULT   = _get_desktop() / "Pipeline_Helpers" / "Inverted_Cases" / "SI_NIfTI_Converted"
    PATH_TO_DCM2NIIX   = _get_dcm2niix_path()

    convert_dicom_to_nifti(
        source_dir=SOURCE_DIR_DEFAULT,
        dest_dir=DEST_DIR_DEFAULT,
        dcm2niix=PATH_TO_DCM2NIIX,
        fname_pattern="%p_%s",
        keep_json=True,
        gzip=True,
        no_acq_append=True,
    )
"""
# Import modules ------------------------------------------------------------
import os
import sys
import shutil
import subprocess
from typing import Iterable
from pathlib import Path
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

def _get_dcm2niix_path() -> str:
    """
    Locate the dcm2niix executable and return its absolute path.
    Search order:
      1) PATH (shutil.which)
      2) Current Python env (sys.prefix) typical locations
      3) Active conda prefix (CONDA_PREFIX) typical locations
      4) A few common install paths (Windows)

    Raises
    ------
    FileNotFoundError
        If dcm2niix cannot be found.
    """

    # 1) PATH lookup (handles both Windows and POSIX)
    for name in ( "dcm2niix.exe" if os.name == "nt" else "dcm2niix", "dcm2niix" ):
        hit = shutil.which(name)
        if hit:
            return str(Path(hit).resolve())

    def _candidates_for_prefix(prefix: Path) -> list[Path]:
        if os.name == "nt":
            return [
                prefix / "Library" / "bin" / "dcm2niix.exe",
                prefix / "Scripts" / "dcm2niix.exe",
                prefix / "bin" / "dcm2niix.exe",
            ]
        else:
            return [prefix / "bin" / "dcm2niix"]

    # 2) Current Python environment prefix (useful for conda/venv)
    prefixes: list[Path] = [Path(sys.prefix)]

    # 3) Active conda environment (if any)
    conda_prefix = os.environ.get("CONDA_PREFIX")
    if conda_prefix:
        prefixes.append(Path(conda_prefix))

    # Check typical locations under these prefixes
    for pref in prefixes:
        for cand in _candidates_for_prefix(pref):
            if cand.exists():
                return str(cand.resolve())

    # 4) Common Windows install paths (best-effort)
    if os.name == "nt":
        common = [
            Path("C:/Program Files/dcm2niix/dcm2niix.exe"),
            Path("C:/Program Files (x86)/dcm2niix/dcm2niix.exe"),
        ]
        for cand in common:
            if cand.exists():
                return str(cand.resolve())

    raise FileNotFoundError(
        "dcm2niix executable not found. "
        "Ensure it is on your PATH or installed in the active environment "
        "(e.g. `conda install -c conda-forge dcm2niix`)."
    )


# Primary function ----------------------------------------------------------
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


# Main function -------------------------------------------------------------
def convert_dicom_to_nifti(
    source_dir: str | Path,
    dest_dir: str | Path,
    *,
    dcm2niix: str = "dcm2niix",
    fname_pattern: str = "%p_%s",
    keep_json: bool = True,
    gzip: bool = True,
    no_acq_append: bool = True,
) -> Path:
    """
    Convert a DICOM tree → NIfTI using dcm2niix.

    Parameters
    ----------
    source_dir : Path to the DICOM input tree (must exist).
    dest_dir   : Target NIfTI root to write into (its parent must exist; this
                 folder will be created if missing).

    Notes
    -----
    - Validates the *parent* of dest_dir (so you can point directly at the final output folder).
    - Mirrors the input tree structure under dest_dir.
    """
    # Resolve & validate source and destination parent
    src = _validate_src(source_dir)
    dest = Path(dest_dir).expanduser().resolve()
    dest_parent = _validate_dest(dest.parent)

    # Ensure outputs won't go inside 'src'; allow 'src' inside 'dest_parent'
    _assert_safe_copy(src, dest_parent, out_subdirs=(dest.name,))

    # Create dest_dir if needed
    if dest.exists() and not dest.is_dir():
        raise RuntimeError(f"Destination exists and is not a directory: {dest}")
    dest.mkdir(parents=True, exist_ok=True)

    # Resolve dcm2niix
    exe = _get_dcm2niix_path() if dcm2niix == "dcm2niix" else str(dcm2niix)

    # dcm2niix flags
    z_flag = "y" if gzip else "n"
    b_flag = "y" if keep_json else "n"
    ba_flag = "n" if no_acq_append else "y"

    # Walk input tree and convert per DICOM-containing folder
    for root, _dirs, _files in os.walk(src):
        root_path = Path(root)
        if not _folder_has_dicom(root_path):
            continue

        rel = root_path.relative_to(src)
        out_dir = dest / rel
        out_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            exe,
            "-z", z_flag,
            "-ba", ba_flag,
            "-b",  b_flag,
            "-f",  fname_pattern,
            "-o",  str(out_dir),
            str(root_path),
        ]
        try:
            subprocess.run(cmd, check=True)
        except subprocess.CalledProcessError:
            # Skip this folder, continue others
            continue
        except FileNotFoundError:
            raise FileNotFoundError(f"dcm2niix not found: {exe}")

    return dest

if __name__ == "__main__":
    # Set defaults
    SOURCE_DIR_DEFAULT = _get_desktop() / "Pipeline_Helpers" / "Inverted_Cases" / "SI_Fixed"
    DEST_DIR_DEFAULT  = _get_desktop() / "Pipeline_Helpers" / "Inverted_Cases"  / "SI_NIfTI_Converted"
    PATH_TO_DCM2NIIX =  _get_dcm2niix_path()

    # Run function
    convert_dicom_to_nifti(
        source_dir=   SOURCE_DIR_DEFAULT,
        dest_dir=  DEST_DIR_DEFAULT,
        dcm2niix= PATH_TO_DCM2NIIX,
    )
