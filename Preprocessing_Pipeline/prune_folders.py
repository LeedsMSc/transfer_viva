"""
Prune & Normalize a DICOM Folder Tree
=====================================

Overview
--------
This script copies a source directory tree to a new destination while:

1) **Pruning** entire subfolders whose names contain any of a set of
   case-insensitive keywords (e.g. "Lung", "Bone", "FX").
2) **Normalizing** all directory and file names in the copied tree to a
   safe, tidy convention (spaces → underscores; "1.25" → "1p25";
   characters outside `[A-Za-z0-9_-]` → `_`; collapsed/trimmed `_`).

It is designed to prepare mixed PACS exports for downstream processing.

What it produces
----------------
- A new folder (e.g. `Folders_Pruned/`) that mirrors the source structure,
  excluding pruned subtrees.
- Within this new folder, all names are normalized and deduplicated
  (`_1`, `_2`, …) if collisions would occur.

Safety checks
-------------
- Verifies the source exists and is a directory.
- Verifies the **parent** of the destination exists (the destination itself
  will be created).
- Ensures the planned output path will **not** be placed inside the source
  (prevents recursive self-copy).
- Uses `shutil.copy2` to preserve basic file metadata where possible.

Pruning behavior
----------------
- Pruning is based on **substring** matches against directory *names* only
  (not file names). Matching is case-insensitive.
- Default keywords include common non-body or undesired series labels
  (e.g., "FX", "NAC", "Fused", "Lung", "Bone", "Rejection", "Head", "Legs",
  "Cor", "Sag"). You can pass your own list.

Normalization rules
-------------------
- `" "` → `"_"` in names
- `"(\d+)\.(\d+)"` → `"\1p\2"` (e.g., `"1.25"` → `"1p25"`)
- Characters not in `[A-Za-z0-9_-]` → `"_"` (then collapse multiple `_`)
- Trim leading/trailing underscores
- If the normalized name already exists, append `"_1"`, `"_2"`, …

Main entry point
----------------
`prune_folders(source_dir, dest_dir, exclude_keywords=None) -> Path`

Parameters
----------
- `source_dir` : Path to the input tree (must exist).
- `dest_dir`   : Path to the output tree (its **parent** must exist).
- `exclude_keywords` : Optional list of substrings used to prune directories.

Typical usage
-------------
As a script:

    if __name__ == "__main__":
        PIPELINE_ROOT_IN  = _get_desktop() / "Pipeline_Input_Test"
        PIPELINE_ROOT_OUT = _get_desktop() / "Pipeline_Output_Test"
        prune_folders(
            source_dir=PIPELINE_ROOT_IN,
            dest_dir=PIPELINE_ROOT_OUT / "Folders_Pruned",
            exclude_keywords=[
                "FX","NAC","Fused","Lung","Bone","Rejection","Head","Legs","Cor","Sag"
            ],
        )

Notes
-----
- The function operates non-destructively: the source is never modified.
- Normalization occurs **after** copying, within the destination tree.
- Large trees may take time; progress is per-file copy via `shutil.copy2`.
"""

# Import modules ------------------------------------------------------------
import os
import re
import shutil
from pathlib import Path
from typing import Iterable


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

def _prune_foldertree(
    src_path: Path,
    dst_path: Path,
    exclude_keywords: list[str] | None = None,
) -> Path:
    """
    Copy a folder tree while *pruning* subdirectories by name.

    The copy preserves the relative structure of `src_path` under `dst_path`,
    but any subdirectory whose name contains any of the `exclude_keywords`
    (case-insensitive substring match) is skipped along with its entire subtree.

    Parameters
    ----------
    src_path : Path
        Root of the input tree to copy (must exist).
    dst_path : Path
        Destination root that will be created. Must not already exist.
    exclude_keywords : list[str] | None
        Substrings that trigger pruning of directories. Matching is
        case-insensitive and applies to directory *names* only (not to files).

    Returns
    -------
    Path
        The created destination root (`dst_path`).

    Raises
    ------
    RuntimeError
        If `src_path` does not exist or is not a directory.
        If creating `dst_path` fails because it already exists or due to I/O errors.

    Notes
    -----
    - File copies use `shutil.copy2` to preserve basic metadata (mtime, mode where possible).
    - Files in pruned directories are not copied at all.
    - Matching is simple substring matching; e.g. keyword `"lung"` matches `"LUNG"`, `"lung_lowdose"`.

    Examples
    --------
    >>> _prune_foldertree(
    ...     Path("/data/raw"),
    ...     Path("/data/filtered"),
    ...     exclude_keywords=["Lung", "Bone", "FX"]
    ... )
    PosixPath('/data/filtered')
    """
    if not src_path.is_dir():
        raise RuntimeError(f"Source folder does not exist: {src_path}")
    dst_path.mkdir(parents=True, exist_ok=False)

    lowered_kw = [kw.lower() for kw in (exclude_keywords or [])]

    def should_prune(dirname: str) -> bool:
        return any(kw in dirname.lower() for kw in lowered_kw)

    for root, dirs, files in os.walk(src_path, topdown=True):
        # prune unwanted dirs in-place (prevents descent)
        dirs[:] = [d for d in dirs if not should_prune(d)]

        rel = Path(root).relative_to(src_path)
        target_dir = dst_path / rel
        target_dir.mkdir(parents=True, exist_ok=True)

        for f in files:
            shutil.copy2(Path(root) / f, target_dir / f)

    return dst_path

def _normalise_foldertree_names(root: Path) -> Path:
    """
    Normalize all directory and file names *in place* within `root`.

    Normalization rules
    -------------------
    - Spaces → underscore (`" " -> "_"`)
    - Decimal tokens `"1.25"` → `"1p25"` (period replaced with `"p"` in number-number patterns)
    - Any character not in `[A-Za-z0-9_-]` → underscore
    - Collapse multiple underscores to a single underscore
    - Trim leading/trailing underscores
    - If a normalized name collides with an existing name, append `"_1"`, `"_2"`, ... to make it unique.

    Order of operations
    -------------------
    1) Files are renamed first (top-down walk) so their parent directories still exist.
    2) Directories are renamed afterwards (bottom-up walk) so child paths are valid during the walk.

    Parameters
    ----------
    root : Path
        Root directory whose contents will be renamed. Must exist.

    Returns
    -------
    Path
        The same `root` path, after normalization has been applied.

    Raises
    ------
    RuntimeError
        If `root` does not exist or is not a directory.

    Examples
    --------
    - `"My Series 1.25mm (final)"` → `"My_Series_1p25mm_final"`
    - `"weird@@name///"` → `"weird_name"`

    Notes
    -----
    - Only names are changed; file contents are untouched.
    - The function attempts to keep renames deterministic within a single run,
      but uniqueness suffixes depend on current filesystem state.
    """
    if not root.is_dir():
        raise RuntimeError(f"Directory not found: {root}")

    _SAFE_CHARS = re.compile(r"[^A-Za-z0-9_\-]")

    def normalise_name(name: str) -> str:
        name = name.replace(" ", "_")
        name = re.sub(r"(\d+)\.(\d+)", r"\1p\2", name)
        name = _SAFE_CHARS.sub("_", name)
        name = re.sub(r"_+", "_", name).strip("_")
        return name or "unnamed"

    def uniquify(target: Path) -> Path:
        if not target.exists():
            return target
        stem, suffix = target.stem, target.suffix
        parent = target.parent
        i = 1
        while True:
            candidate = parent / f"{stem}_{i}{suffix}"
            if not candidate.exists():
                return candidate
            i += 1

    # files first (topdown True so we can rename files before dirs below)
    for cur_root, _dirs, files in os.walk(root, topdown=True):
        cur_root_p = Path(cur_root)
        for name in files:
            src = cur_root_p / name
            new_name = normalise_name(name)
            if new_name != name:
                dst = uniquify(cur_root_p / new_name)
                src.rename(dst)

    # then directories bottom-up (so renames don't break the walk)
    for cur_root, dirs, _files in os.walk(root, topdown=False):
        cur_root_p = Path(cur_root)
        for name in dirs:
            src = cur_root_p / name
            new_name = normalise_name(name)
            if new_name != name:
                dst = uniquify(cur_root_p / new_name)
                src.rename(dst)

    return root


# Main function -------------------------------------------------------------
def prune_folders(
    source_dir: str | Path,
    dest_dir: str | Path,
    exclude_keywords: list[str] | None = None,
) -> Path:
    """
    Validate paths, copy with pruning into `dest_dir`, then normalise names.

    Parameters
    ----------
    source_dir : str | Path
        Path to the DICOM input tree (must exist).
    dest_dir   : str | Path
        Target directory to create and write into. Its *parent* must exist.
        This folder will be created if missing.

    Notes
    -----
    - Validates the *parent* of `dest_dir` (so you can pass the final output folder).
    - Ensures planned output (`dest_dir.name`) won't be placed inside the source tree.
    - Mirrors the input tree under `dest_dir`, skipping subfolders whose names contain
      any of `exclude_keywords` (case-insensitive). After copying, normalises all names.
    """
    # Resolve & validate inputs
    src = _validate_src(source_dir)
    dest = Path(dest_dir).expanduser().resolve()
    dest_parent = _validate_dest(dest.parent)

    # Safety: ensure planned output (dest.name) won't be inside 'src'
    _assert_safe_copy(src, dest_parent, out_subdirs=(dest.name,))

    # Defaults for pruning keywords
    exclude = [] if exclude_keywords is None else exclude_keywords

    # Copy with pruning, then normalise names in place
    work_dir = _prune_foldertree(src, dest, exclude_keywords=exclude)
    _normalise_foldertree_names(work_dir)

    # Complete function
    print("Function completed successfully.")
    return work_dir

if __name__ == "__main__":
    # Set defaults
    PIPELINE_ROOT_IN = _get_desktop() / "Pipeline_Input_Test"
    PIPELINE_ROOT_OUT = _get_desktop() / "Pipeline_Output_Test"
    SOURCE_DIR_DEFAULT = PIPELINE_ROOT_IN
    DEST_DIR_DEFAULT = PIPELINE_ROOT_OUT / "Folders_Pruned"
    EXCLUDE_KEYWORDS_DEFAULT = [
        "FX", "NAC", "Fused", "Lung", "Bone", "Rejection", "Head",
        "Legs", "Cor", "Sag"
    ]
    
    # Run function
    prune_folders(
        source_dir=SOURCE_DIR_DEFAULT,
        dest_dir=DEST_DIR_DEFAULT,
        exclude_keywords=EXCLUDE_KEYWORDS_DEFAULT,
    )
