"""
Segmentation module for CT body composition analysis.

This module provides functions to:
- Validate model and input paths.
- Run vertebrae segmentation (T12–L4) using TotalSegmentator.
- Crop CT scans to vertebra-defined ranges.
- Build nnU-Net input/output file lists.
- Run nnU-Net tissue segmentation (muscle, fat, etc.) on cropped scans.

Main entry point:
    segment_tissues(model_path, input_path, ...)

The workflow produces cropped CT scans and corresponding tissue segmentation
masks that can be passed to downstream body composition metric calculations.
"""

# Import modules ------------------------------------------------------------
import os
import shutil
import subprocess
from pathlib import Path
from typing import Iterable
import torch
import numpy as np
import nibabel as nib
from nibabel.orientations import aff2axcodes
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor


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
        home / "OneDrive" / "Desktop",
        home / "Desktop",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise RuntimeError("Desktop folder not found")


# Primary functions ---------------------------------------------------------
def _validate_model_path(model_path: str | Path) -> Path:
    """
    Validate and resolve model path for nnUNet prediction.
    Must contain 'fold_5' with a valid checkpoint.

    Returns
    -------
    Path
        Resolved model path.

    Raises
    ------
    RuntimeError
        If validation fails (missing folder or checkpoint).
    """
    p = Path(os.path.expandvars(str(model_path))).expanduser().resolve()
    if not p.exists():
        raise RuntimeError(f"Model path not found: {p}")
    if not p.is_dir():
        raise RuntimeError(f"Model path is not a directory: {p}")

    fold_5 = p / "fold_5"
    if not fold_5.is_dir():
        raise RuntimeError(f"Model path missing required 'fold_5' directory: {fold_5}")
    checkpoints = {f.name for f in fold_5.glob('checkpoint_*.pth')}
    if not checkpoints & {"checkpoint_best.pth", "checkpoint_final.pth"}:
        raise RuntimeError(f"'fold_5' missing a valid checkpoint file: {fold_5}")

    return p

def _validate_input_path(src: str | Path) -> Path:
    """
    Validate and resolve input root path.
    Must be a directory with at least one .nii/.nii.gz file,
    or a single .nii/.nii.gz file.

    Returns
    -------
    Path
        Resolved input path.

    Raises
    ------
    RuntimeError
        If validation fails (missing path, wrong type, or no files).
    """
    p = Path(os.path.expandvars(str(src))).expanduser().resolve()
    if not p.exists():
        raise RuntimeError(f"Input not found: {p}")

    if p.is_file():
        if not (p.name.endswith(".nii") or p.name.endswith(".nii.gz")):
            raise RuntimeError(f"Input file must be .nii or .nii.gz: {p}")
    elif p.is_dir():
        nii_files = list(p.rglob("*.nii")) + list(p.rglob("*.nii.gz"))
        if not nii_files:
            raise RuntimeError(f"Input directory contains no .nii/.nii.gz files: {p}")
    else:
        raise RuntimeError(f"Input path must be a file or directory: {p}")

    return p

def _collect_files(src: Path) -> list[Path]:
    """
    Given a validated src path (file or directory), return a list of .nii/.nii.gz files.

    Returns
    -------
    list of Path
        List of NIfTI file paths found.

    Raises
    ------
    None
    """
    if src.is_file():
        return [src]
    return sorted(
        list(src.rglob("*.nii.gz")) + list(src.rglob("*.nii")),
        key=lambda p: p.name.lower()
    )

def _segment_t12_to_l4_totalsegmentator(
    nii_file: Path,
    roi_subset: Iterable[str] = ("vertebrae_T12", "vertebrae_L1", "vertebrae_L2", "vertebrae_L3", "vertebrae_L4"),
    out_root: Path | None = None,
    per_case_subdir: bool = False,
) -> Path:
    """
    Run TotalSegmentator for selected vertebra ROIs.

    Parameters
    ----------
    nii_file : Path
        Input .nii or .nii.gz file.
    roi_subset : Iterable[str], optional
        Vertebra ROI names to segment (default: T12–L4).
    out_root : Path | None, optional
        Root output directory; defaults to <nii.parent>/Tissue_Segmentation/Vertebra_Segmentation.
    per_case_subdir : bool, optional
        If True, writes outputs into a subfolder named after the input stem.

    Returns
    -------
    Path
        Directory containing the generated vertebra masks.

    Raises
    ------
    RuntimeError
        If TotalSegmentator is missing or returns incomplete outputs.
    """
    if shutil.which("TotalSegmentator") is None:
        raise RuntimeError("TotalSegmentator not found in PATH. Activate the correct environment.")

    # Decide output root and per-case directory
    vertebra_root = (out_root or (nii_file.parent / "Tissue_Segmentation" / "Vertebra_Segmentation"))
    vertebra_root.mkdir(parents=True, exist_ok=True)

    # Optional per-case subdir (useful if you later collate multiple outputs per case)
    stem = nii_file.name[:-7] if nii_file.suffixes[-2:] == [".nii", ".gz"] else nii_file.stem
    case_dir = vertebra_root / stem if per_case_subdir else vertebra_root
    case_dir.mkdir(parents=True, exist_ok=True)

    # Build and run command
    roi_subset = tuple(roi_subset)
    cmd = ["TotalSegmentator", "-i", str(nii_file), "-o", str(case_dir), "--roi_subset", *roi_subset]
    print(f"[info] TotalSegmentator on {nii_file.name} → {case_dir}")
    print(f"[cmd]  {' '.join(cmd)}")
    try:
        subprocess.run(cmd, check=True)
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"TotalSegmentator failed for {nii_file} (exit {e.returncode})") from e

    # Verify expected outputs
    missing = [roi for roi in roi_subset if not (case_dir / f"{roi}.nii.gz").exists()]
    if missing:
        raise RuntimeError(f"Missing expected outputs in {case_dir}: {', '.join(missing)}")

    return case_dir

def _crop_scan_to_vertebrae_range(
    img_file: Path,
    vertebra_dir: Path,
    roi_subset: list[str],
    *,
    margin_mm: float = 5.0,
    out_filename: str = "cropped_scan.nii.gz",
) -> Path:
    """
    Crop a scan along the S/I axis using one or two vertebra masks.

    Parameters
    ----------
    img_file : Path
        Path to the input CT NIfTI.
    vertebra_dir : Path
        Folder containing vertebra masks (e.g., vertebrae_T12.nii.gz).
    roi_subset : list[str]
        One or two ROI names that define the inferior/superior crop span.
    margin_mm : float, optional
        Extra margins (mm) on both ends of the span (default: 5.0).
    out_filename : str, optional
        Output filename within <img.parent>/Tissue_Segmentation (default: 'cropped_scan.nii.gz').

    Returns
    -------
    Path
        Path to the written cropped image.

    Raises
    ------
    ValueError
        If roi_subset length is not 1 or 2.
    FileNotFoundError
        If any requested mask is missing.
    RuntimeError
        If image/mask grids mismatch or masks are empty.
    """
    if not (1 <= len(roi_subset) <= 2):
        raise ValueError(f"roi_subset must have length 1 or 2, got {len(roi_subset)}: {roi_subset}")

    def _si_axis_from_affine(affine: np.ndarray) -> int:
        ax = aff2axcodes(affine)
        if 'S' in ax: return ax.index('S')
        if 'I' in ax: return ax.index('I')
        return 2

    def _mask_span_si(mask_img: nib.Nifti1Image, si_axis: int) -> tuple[int, int]:
        data = mask_img.get_fdata() > 0
        presence = np.any(data, axis=tuple(a for a in (0,1,2) if a != si_axis))
        idxs = np.flatnonzero(presence)
        if idxs.size == 0:
            raise RuntimeError("Mask is empty along S/I axis.")
        return int(idxs.min()), int(idxs.max())

    # --- load scan
    img = nib.load(str(img_file))
    si_axis = _si_axis_from_affine(img.affine)
    spacing = img.header.get_zooms()
    si_spacing = spacing[si_axis]
    margin_slices = int(round(max(0.0, margin_mm) / si_spacing))

    # --- load selected masks and validate grid
    spans = []
    for roi in roi_subset:
        mp = vertebra_dir / f"{roi}.nii.gz"
        if not mp.exists():
            raise FileNotFoundError(f"Missing mask: {mp}")
        m = nib.load(str(mp))
        if img.shape != m.shape or not np.allclose(img.affine, m.affine, atol=1e-3):
            raise RuntimeError(f"Grid mismatch for mask {mp.name}: shapes {img.shape}/{m.shape} or affines differ.")
        spans.append(_mask_span_si(m, si_axis))

    # --- determine crop span
    if len(spans) == 1:
        inf, sup = spans[0]
    else:
        inf = min(s[0] for s in spans)
        sup = max(s[1] for s in spans)

    start = max(0, inf - margin_slices)
    stop  = min(img.shape[si_axis] - 1, sup + margin_slices)

    # --- crop
    slicer = [slice(None)] * 3
    slicer[si_axis] = slice(start, stop + 1)
    cropped = img.get_fdata()[tuple(slicer)]

    # --- adjust affine
    offset_vox = np.zeros(3)
    offset_vox[si_axis] = start
    new_affine = img.affine.copy()
    new_affine[:3, 3] = img.affine[:3, 3] + img.affine[:3, :3].dot(offset_vox)

    # --- save
    out_dir = img_file.parent / "Tissue_Segmentation"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_filename
    nib.save(nib.Nifti1Image(cropped, new_affine, header=img.header), str(out_path))

    print(f"[ok] Cropped image written: {out_path}")
    print(f"[info] S/I axis={si_axis} | spacing={si_spacing:.3f} mm | slices {start}..{stop} (from {inf}..{sup}, margin {margin_mm} mm)")
    return out_path

def _build_file_lists(files: list[Path]) -> tuple[list[list[str]], list[str]]:
    """
    Build nnU-Net input/output file lists from cropped scans.

    Parameters
    ----------
    files : list[Path]
        List of cropped scan paths.

    Returns
    -------
    tuple[list[list[str]], list[str]]
        input_files as [[in1], [in2], ...], and output base paths without extensions.
    """
    input_files: list[list[str]] = []
    output_files: list[str] = []

    for f in files:
        # outputs directly in the same Tissue_Segmentation folder as the cropped scan
        out_dir = f.parent
        base = out_dir / "tissue_segmentation"
        input_files.append([str(f)])
        output_files.append(str(base))

    return input_files, output_files

def _run_nnunet_prediction(
    model_path: Path,
    checkpoint_type: str,
    input_files_nn: list[list[str]],
    output_files_nn: list[str],
    *,
    folds: Iterable[int] = (5,),
    save_probabilities: bool,
    overwrite: bool,
    maxprocesses: int,
    num_parts: int,
    part_id: int,
    tile_step_size: float = 0.5,
    use_gaussian: bool = True,
    use_mirroring: bool = True,
) -> None:
    """
    Initialize nnUNetPredictor and run prediction.

    Parameters
    ----------
    model_path : Path
        Trained model folder.
    checkpoint_type : {"best", "final"}
        Which checkpoint to load.
    input_files_nn : list[list[str]]
        List of lists of input file paths (nnU-Net format).
    output_files_nn : list[str]
        Output base paths (without extensions).
    folds : Iterable[int], optional
        Folds to use (default: (5,)).
    save_probabilities : bool
        Whether to export probability maps.
    overwrite : bool
        Overwrite existing outputs.
    maxprocesses : int
        Parallel workers for preprocessing/export.
    num_parts : int
        Split workload for multi-part inference.
    part_id : int
        Index of the current part.
    tile_step_size : float, optional
        Sliding window step (default: 0.5).
    use_gaussian : bool, optional
        Use Gaussian blending (default: True).
    use_mirroring : bool, optional
        Use mirroring (default: True).

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        If initialization or prediction fails.
    """
    checkpoint_name = "checkpoint_best.pth" if checkpoint_type == "best" else "checkpoint_final.pth"
    device = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")

    predictor = nnUNetPredictor(
        tile_step_size=tile_step_size,
        use_gaussian=use_gaussian,
        use_mirroring=use_mirroring,
        perform_everything_on_device=True,
        device=device,
        verbose=False,
        verbose_preprocessing=False,
        allow_tqdm=True,
    )
    predictor.initialize_from_trained_model_folder(
        str(model_path),
        use_folds=tuple(folds),
        checkpoint_name=checkpoint_name,
    )

    nprep = max(1, min(maxprocesses, len(input_files_nn)))
    nexp  = max(1, min(maxprocesses, len(output_files_nn)))

    predictor.predict_from_files(
        input_files_nn,
        output_files_nn,
        save_probabilities=save_probabilities,
        overwrite=overwrite,
        num_processes_preprocessing=nprep,
        num_processes_segmentation_export=nexp,
        folder_with_segs_from_prev_stage=None,
        num_parts=num_parts,
        part_id=part_id,
    )


# Main function ------------------------------------------------------------
def segment_tissues(
    model_path: str | Path,
    input_path: str | Path,
    checkpoint_type: str = "final",
    save_probabilities: bool = False,
    overwrite: bool = False,
    maxprocesses: int = 4,
    num_parts: int = 1,
    part_id: int = 0,
) -> None:
    """
    Run vertebrae segmentation (T12–L4), crop scans, and predict tissue segmentation with nnU-Net.

    Parameters
    ----------
    model_path : str | Path
        Trained nnU-Net model folder (must contain fold_5 checkpoint).
    input_path : str | Path
        Path to a NIfTI file or a directory of NIfTI files.
    checkpoint_type : {"best", "final"}, optional
        Which checkpoint to load (default: "final").
    save_probabilities : bool, optional
        Export probability maps (default: False).
    overwrite : bool, optional
        Overwrite existing outputs (default: False).
    maxprocesses : int, optional
        Parallel workers for preprocessing/export (default: 4).
    num_parts : int, optional
        Split workload for multi-part inference (default: 1).
    part_id : int, optional
        Index of the current part (default: 0).

    Returns
    -------
    None

    Raises
    ------
    RuntimeError
        If validation fails or required intermediate files are missing.
    """
    model_path = _validate_model_path(model_path)
    input_path = _validate_input_path(input_path)
    
    input_files = _collect_files(input_path)
    if not input_files:
        raise RuntimeError(f"No NIfTI files found in {input_path}")

    roi_subset = ["vertebrae_T12", "vertebrae_L1", "vertebrae_L2", "vertebrae_L3", "vertebrae_L4"]
    cropped_files: list[Path] = []

    for nii_file in input_files:
        vdir = _segment_t12_to_l4_totalsegmentator(nii_file, roi_subset=roi_subset)

        _crop_scan_to_vertebrae_range(
            nii_file,
            vdir,
            roi_subset=[roi_subset[i] for i in (0, 4)],
            margin_mm=5.0,
            out_filename="cropped_scan.nii.gz",
        )

        cropped_path = nii_file.parent / "Tissue_Segmentation" / "cropped_scan.nii.gz"
        if not cropped_path.exists():
            raise RuntimeError(f"Cropped file missing: {cropped_path}")
        cropped_files.append(cropped_path)

    input_files_nn, output_files_nn = _build_file_lists(cropped_files)
    _run_nnunet_prediction(
        model_path,
        checkpoint_type,
        input_files_nn,
        output_files_nn,
        folds=(5,),
        save_probabilities=save_probabilities,
        overwrite=overwrite,
        maxprocesses=maxprocesses,
        num_parts=num_parts,
        part_id=part_id,
    )

if __name__ == "__main__":
    segment_tissues(
        model_path=get_desktop() / "Segmentation_Pipeline" / "nnUNetTrainer__nnUNetResEncUNetXLPlans__2d",
        input_path=get_desktop() / "Pipeline_Output_Test",
        checkpoint_type="final",
        save_probabilities=False,
        overwrite=False,
        maxprocesses=4,
        num_parts=1,
        part_id=0,
    )
