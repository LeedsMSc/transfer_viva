# Import modules ------------------------------------------------------------
import os
from pathlib import Path
from typing import Dict, Tuple, Optional


# Support functions ---------------------------------------------------------
def _strip_nii_ext(name: str) -> str:
    """Return `name` without .nii or .nii.gz."""
    return name.replace(".nii.gz", "").replace(".nii", "")


# Primary functions ----------------------------------------------------------
def rename_first_segment_to_node_name() -> None:
    """
    For each vtkMRMLSegmentationNode in the scene, rename its first segment to
    the node's name without '.nii' or '.nii.gz'.
    """
    import slicer

    for seg_node in slicer.util.getNodesByClass("vtkMRMLSegmentationNode"):
        seg_name_clean = _strip_nii_ext(seg_node.GetName())
        segmentation = seg_node.GetSegmentation()
        if segmentation.GetNumberOfSegments() == 0:
            continue
        first_seg_id = segmentation.GetNthSegmentID(0)
        segmentation.GetSegment(first_seg_id).SetName(seg_name_clean)

def merge_total_body_fat(
    *,
    torso_node_name: str = "torso_fat.nii.gz",
    subq_node_name: str = "subcutaneous_fat.nii.gz",
    output_node_name: str = "total_body_fat",
) -> "object":
    """
    Merge first segment of `torso_node_name` and `subq_node_name` by UNION
    into a new vtkMRMLSegmentationNode named `output_node_name`.
    Returns the created node.
    """
    import slicer

    torso = slicer.util.getNode(torso_node_name)
    subq = slicer.util.getNode(subq_node_name)

    combined = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentationNode", output_node_name)
    combined.CreateDefaultDisplayNodes()

    for src in (torso, subq):
        seg_id = src.GetSegmentation().GetNthSegmentID(0)
        combined.GetSegmentation().CopySegmentFromSegmentation(src.GetSegmentation(), seg_id)

    editor_widget = slicer.qMRMLSegmentEditorWidget()
    editor_widget.setMRMLScene(slicer.mrmlScene)
    editor_node = slicer.mrmlScene.AddNewNodeByClass("vtkMRMLSegmentEditorNode")
    editor_widget.setMRMLSegmentEditorNode(editor_node)
    editor_widget.setSegmentationNode(combined)

    seg = combined.GetSegmentation()
    ids = [seg.GetNthSegmentID(i) for i in range(seg.GetNumberOfSegments())]
    if len(ids) < 2:
        editor_widget.setMRMLSegmentEditorNode(None)
        del editor_widget
        slicer.mrmlScene.RemoveNode(editor_node)
        raise RuntimeError(f"Expected 2 segments but found {len(ids)}")

    editor_widget.setCurrentSegmentID(ids[0])
    editor_widget.setActiveEffectByName("Logical operators")
    effect = editor_widget.activeEffect()
    effect.setParameter("Operation", "UNION")
    effect.setParameter("ModifierSegmentID", ids[1])
    effect.self().onApply()

    editor_widget.setMRMLSegmentEditorNode(None)
    del editor_widget
    slicer.mrmlScene.RemoveNode(editor_node)

    seg.RemoveSegment(ids[1])
    seg.GetSegment(ids[0]).SetName(output_node_name)

    return combined

def set_segmentation_node_colours(
    colour_mapping: Optional[Dict[str, Tuple[float, float, float]]] = None
) -> None:
    """
    Set per-node colours for all segments in each vtkMRMLSegmentationNode.
    Node name is matched after stripping '.nii/.nii.gz'.
    """
    import slicer

    if colour_mapping is None:
        colour_mapping = {
            "total_body_fat":   (153/255.0, 204/255.0, 255/255.0),
            "torso_fat":        (63/255.0, 128/255.0, 207/255.0),
            "subcutaneous_fat": (30/255.0, 58/255.0, 93/255.0),
            "skeletal_muscle":  (60/255.0, 153/255.0, 10/255.0),
        }

    for node in slicer.util.getNodesByClass("vtkMRMLSegmentationNode"):
        base = _strip_nii_ext(node.GetName())
        colour = colour_mapping.get(base)
        if not colour:
            continue
        node.CreateDefaultDisplayNodes()
        segmentation = node.GetSegmentation()
        for i in range(segmentation.GetNumberOfSegments()):
            seg_id = segmentation.GetNthSegmentID(i)
            segmentation.GetSegment(seg_id).SetColor(*colour)


# Main function -------------------------------------------------------------
def run_slicer_segmentation_updates(
    *,
    do_rename: bool = True,
    do_merge: bool = True,
    do_colour: bool = True,
    torso_node_name: str = "torso_fat.nii.gz",
    subq_node_name: str = "subcutaneous_fat.nii.gz",
    merged_node_name: str = "total_body_fat",
) -> None:
    """
    Execute the requested segmentation operations on the current Slicer scene.
    """
    if do_rename:
        rename_first_segment_to_node_name()
    if do_merge:
        merge_total_body_fat(
            torso_node_name=torso_node_name,
            subq_node_name=subq_node_name,
            output_node_name=merged_node_name,
        )
    if do_colour:
        set_segmentation_node_colours()

if __name__ == "__main__":

    # Set defaults
    DO_RENAME_DEFAULT = True
    DO_MERGE_DEFAULT = True
    DO_COLOUR_DEFAULT = True
    TORSO_NODE_DEFAULT = "torso_fat.nii.gz"
    SUBQ_NODE_DEFAULT = "subcutaneous_fat.nii.gz"
    MERGED_NODE_DEFAULT = "total_body_fat"

    # Run function
    run_slicer_segmentation_updates(
        do_rename=DO_RENAME_DEFAULT,
        do_merge=DO_MERGE_DEFAULT,
        do_colour=DO_COLOUR_DEFAULT,
        torso_node_name=TORSO_NODE_DEFAULT,
        subq_node_name=SUBQ_NODE_DEFAULT,
        merged_node_name=MERGED_NODE_DEFAULT,
    )
