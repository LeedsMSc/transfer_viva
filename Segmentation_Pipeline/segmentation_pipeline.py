"""
Body Composition: Segmentation → Metrics
=======================================

Overview
--------
This script runs a two-stage pipeline on a set of NIfTI scans:

1) **Segmentation** — calls ``segment_tissues`` (crop + nnUNet inference).
2) **Metrics** — calls ``calculate_metrics`` on the same input path.

Both functions are expected to be available from local modules:
``_segment_tissues.segment_tissues`` and ``_calculate_metrics.calculate_metrics``.

Inputs
------
The pipeline is driven entirely by CLI arguments (see "CLI usage").
Key parameters:

- ``--scan_data`` (str, required)
    Path to a single NIfTI file or a directory containing scans to process.

- ``--model_path`` (str, required)
    Path to the trained nnUNet model folder used for inference.

- ``--checkpoint_type`` ({"best","final"}, default: "final")
    Which checkpoint to load for nnUNet inference.

- ``--save_probabilities`` (flag)
    If set, also write class probability maps from nnUNet.

- ``--overwrite`` (flag)
    If set, allow existing segmentation outputs to be overwritten.

- ``--maxprocesses`` (int, default: 4)
    Maximum concurrent processes for preprocessing/inference, as supported by
    your implementation of ``segment_tissues``.

- ``--num_parts`` (int, default: 1)
    Number of dataset partitions (for distributed/array jobs).

- ``--part_id`` (int, default: 0)
    Which partition to process (0-indexed).

Behavior
--------
- Validates that ``--model_path`` is provided before starting.
- Runs segmentation first; upon successful completion, runs metrics on the
  same ``--scan_data`` path.
- Any exceptions raised by the underlying functions will bubble up.

CLI usage
---------
Example (single-GPU or CPU):

    python run_pipeline.py \
        --scan_data "D:/Data/NIfTI/Batched_Scans/Batch_01" \
        --model_path "D:/Models/nnUNet/TaskXXX_BodyComp/nnUNetTrainer__nnUNetPlans" \
        --checkpoint_type final \
        --save_probabilities \
        --overwrite \
        --maxprocesses 4

Partitioned run (e.g., array job):

    python run_pipeline.py \
        --scan_data "/data/NIfTI" \
        --model_path "/models/TaskXXX_BodyComp" \
        --num_parts 8 \
        --part_id 3

Notes
-----
- Ensure nnUNet and its dependencies (e.g., CUDA/cuDNN if using GPU) are set up
  and compatible with the environment used by ``segment_tissues``.
- The destination of segmentation outputs and where metrics are written are
  determined by those underlying functions.
"""

# Import modules ------------------------------------------------------------
import argparse
from _segment_tissues import segment_tissues
from _calculate_metrics import calculate_metrics


# Main function ------------------------------------------------------------
def run_pipeline(args: argparse.Namespace) -> None:
    """
    Orchestrates segmentation (cropping + nnUNet) and metrics calculation.
    """
    if args.model_path is None:
        raise RuntimeError("model_path is required for segmentation.")
    segment_tissues(
        model_path=args.model_path,
        input_path=args.scan_data,
        checkpoint_type=args.checkpoint_type,
        save_probabilities=args.save_probabilities,
        overwrite=args.overwrite,
        maxprocesses=args.maxprocesses,
        num_parts=args.num_parts,
        part_id=args.part_id,
    )

    calculate_metrics(args.scan_data)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Body composition pipeline: segmentation + metrics."
    )
    parser.add_argument("--scan_data", required=True, help="Input file or directory of NIfTI scans.")
    parser.add_argument("--model_path", required=True, help="nnUNet trained model folder.")
    parser.add_argument("--checkpoint_type", choices=["best", "final"], default="final")
    parser.add_argument("--save_probabilities", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--maxprocesses", type=int, default=4)
    parser.add_argument("--num_parts", type=int, default=1)
    parser.add_argument("--part_id", type=int, default=0)
    input_args = parser.parse_args()
    run_pipeline(args=input_args)