CT Muscle and Fat Segmentation for Skeletal Muscle, SAT, VAT, and Muscular Fat

Original authors: Yaqian Chen
, Hanxue Gu
, Yuwen Chen
, Jicheng Yang
, Haoyu Dong
, Joseph Y. Cao
, Adrian Camarena
, Christopher Mantyh
, Roy Colglazier
, and Maciej Mazurowski
.

Please email yaqian.chen@duke.edu
regarding the original code and paper.

This repository builds on the official code for the paper:
Automated Muscle and Fat Segmentation in Computed Tomography for Comprehensive Body Composition Analysis

We have adapted the workflow and scripts to integrate into a simplified pipeline with flexible metrics calculation. The segmentation models are unchanged and credit remains with the original authors.

Installation
Create a new conda environment:
conda create -n muscle_seg python=3.12
conda activate muscle_seg


Install required packages:
pip install -r requirements.txt


Download the pre-trained nnUNet weights from Google Drive
and place them in the appropriate model directory.

Workflow
The pipeline performs three stages:
Vertebrae segmentation using TotalSegmentator (T12–L4 range).
Cropping and tissue segmentation using nnUNet (muscle, SAT, VAT, and intramuscular fat).
3D body composition analysis (volumes and densities from T12–L4).
Additional metrics (such as bone density, aortic calcium, or other regions of interest) may be added in future updates.

Usage
Basic command
python segmentation_pipeline.py --src <input_path> --model_path <model_path>

Arguments
Argument	Description	Default
--src	Input file or folder of NIfTI scans	required
--model_path	Path to trained nnUNet model folder	required
--checkpoint_type	Use 'best' or 'final' checkpoint	"final"
--save_probabilities	Save probability maps	False
--overwrite	Overwrite existing predictions	False
--maxprocesses	Parallel workers for nnUNet	4
--num_parts	Split workload into parts	1
--part_id	ID of current workload part	0

Example
Process a single scan:
python segmentation_pipeline.py --src patient001.nii.gz --model_path nnUNetTrainer__nnUNetResEncUNetXLPlans__2d

Process a directory:
python segmentation_pipeline.py --src dataset/images --model_path nnUNetTrainer__nnUNetResEncUNetXLPlans__2d --overwrite

Output
Directory structure
Segmentation_Test/
├── Tissue_Segmentation/
│   ├── Vertebra_Segmentation/
│   │   ├── vertebrae_T12.nii.gz
│   │   ├── vertebrae_L3.nii.gz
│   │   └── vertebrae_L4.nii.gz
│   ├── cropped_scan.nii.gz
│   └── tissue_segmentation.nii.gz
└── metrics/
    └── body_composition_3d.csv

Metrics
Current 3D metrics (T12–L4)
Muscle: volume, density (HU)
Subcutaneous fat (SAT): volume, density
Visceral fat (VAT): volume, density
Intramuscular fat (MFAT): volume, density
Total fat: combined VAT + SAT + MFAT
Body volume: segmented body volume within T12–L4
Height (mm): craniocaudal span of cropped volume

Planned / optional metrics
Bone (median HU, cortical density, bone volume)
Aorta (volume, calcium scoring)
Additional regions as required

Tips and Troubleshooting
Input must be in NIfTI format (.nii or .nii.gz).
Ensure axial orientation and coverage (T12–L4 must be present).
If vertebrae masks fail, verify orientation and spacing.
Use --overwrite to rerun over existing cases.

License
This work remains under the original Creative Commons Attribution-NonCommercial 4.0 International License.