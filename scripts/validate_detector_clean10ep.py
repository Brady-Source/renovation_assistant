import csv
import json
import sys
from pathlib import Path

import torch
from PIL import ImageDraw
from torchvision.models import detection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_pil_image

# ========== Read checkpoint and validation records ============
# Purpose: Load your saved weights and guard against accidentally validating on training images.
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.defect_dataset import DefectDataset

CHECKPOINT_PATH = PROJECT / "checkpoints/detector_pilot_clean10ep.pt"
VAL_MANIFEST = PROJECT / "data/splits/pilot_val.csv"
OUTPUT = PROJECT / "outputs/detections/validation_clean10ep"
DISPLAY_THRESHOLD = 0.25

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable.")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True,
)

with VAL_MANIFEST.open(newline="", encoding="utf-8-sig") as handle:
    val_rows = list(csv.DictReader(handle))

val_ids = [row["sample_id"] for row in val_rows]

if len(val_ids) != 2 or len(set(val_ids)) != 2:
    raise ValueError("Expected two unique validation samples.")

if any(row["split"] != "val" for row in val_rows):
    raise ValueError("A non-validation row appears in the manifest.")

if set(val_ids) & set(checkpoint["train_sample_ids"]):
    raise ValueError("Validation samples overlap the checkpoint's training IDs.")

#  =========== Restore the detector ===========
# Purpose: Rebuild the same detector, restore its state, and switch to inference behavior. PyTorch recommends setting evaluation mode before inference
# Match the architecture and preprocessing used during training.
network = detection.fasterrcnn_resnet50_fpn(
    weights=detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
    trainable_backbone_layers=0,
    min_size=checkpoint["min_size"],
    max_size=checkpoint["max_size"],
    box_score_thresh=0.01,
)

input_features = network.roi_heads.box_predictor.cls_score.in_features
network.roi_heads.box_predictor = FastRCNNPredictor(
    input_features,
    num_classes=len(checkpoint["class_names"]),
)

network.load_state_dict(
    checkpoint["model_state_dict"],
    strict=True,
)
network = network.to("cuda")
network.eval()

catalog = DefectDataset(PROJECT / "data/processed/pilot_one_class")
index_by_id = {
    annotation.stem: index
    for index, annotation in enumerate(catalog.annotations)
}

if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise SystemExit(
        f"Output directory is not empty: {OUTPUT}\n"
        "Choose a new output directory to preserve the previous results."
    )

OUTPUT.mkdir(parents=True, exist_ok=True)
print("Checkpoint restored. Validation samples:", val_ids)

# =========== Predict and save overlays ============
# Purpose: Inspect predictions on held-out validation photographs and preserve their coordinates and scores.
for sample_id in val_ids:
    image, target = catalog[index_by_id[sample_id]]

    with torch.inference_mode():
        prediction = network([image.to("cuda")])[0]

    prediction = {
        name: value.cpu()
        for name, value in prediction.items()
    }

    keep = prediction["scores"] >= DISPLAY_THRESHOLD

    print(
        f"{sample_id}: "
        f"ground-truth boxes={len(target['boxes'])}, "
        f"displayed predictions={int(keep.sum().item())}"
    )

    if prediction["scores"].numel():
        print(
            "  Highest returned score:",
            f"{prediction['scores'].max().item():.4f}",
        )
    else:
        print("  No predictions returned above the internal score floor.")

    # Save returned predictions before applying the display filter.
    report = {
        name: value.tolist()
        for name, value in prediction.items()
    }
    report["display_threshold"] = DISPLAY_THRESHOLD

    (OUTPUT / f"{sample_id}_predictions.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    
#  ============= Predict and save overlays ============
# Purpose: Inspect predictions on held-out validation photographs and preserve their coordinates and scores.
for sample_id in val_ids:
    image, target = catalog[index_by_id[sample_id]]

    with torch.inference_mode():
        prediction = network([image.to("cuda")])[0]

    prediction = {
        name: value.cpu()
        for name, value in prediction.items()
    }

    keep = prediction["scores"] >= DISPLAY_THRESHOLD

    print(
        f"{sample_id}: "
        f"ground-truth boxes={len(target['boxes'])}, "
        f"displayed predictions={int(keep.sum().item())}"
    )

    if prediction["scores"].numel():
        print(
            "  Highest returned score:",
            f"{prediction['scores'].max().item():.4f}",
        )
    else:
        print("  No predictions returned above the internal score floor.")

    # Save returned predictions before applying the display filter.
    report = {
        name: value.tolist()
        for name, value in prediction.items()
    }
    report["display_threshold"] = DISPLAY_THRESHOLD

    (OUTPUT / f"{sample_id}_predictions.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )
    preview = to_pil_image(image)
    original_width, original_height = preview.size
    preview.thumbnail((1400, 1400))

    scale_x = preview.width / original_width
    scale_y = preview.height / original_height
    drawing = ImageDraw.Draw(preview)

    # Green rectangles show the existing ground-truth annotations.
    for box in target["boxes"]:
        x1, y1, x2, y2 = box.tolist()
        drawing.rectangle(
            [
                x1 * scale_x, y1 * scale_y,
                x2 * scale_x, y2 * scale_y,
            ],
            outline="lime",
            width=3,
        )

    # Red rectangles show predictions passing the display threshold.
    for box, score in zip(
        prediction["boxes"][keep],
        prediction["scores"][keep],
    ):
        x1, y1, x2, y2 = box.tolist()
        coordinates = [
            x1 * scale_x, y1 * scale_y,
            x2 * scale_x, y2 * scale_y,
        ]

        drawing.rectangle(coordinates, outline="red", width=2)
        drawing.text(
            (coordinates[0], max(0, coordinates[1] - 14)),
            f"{score.item():.2f}",
            fill="red",
        )

    destination = OUTPUT / f"{sample_id}_validation.png"
    preview.save(destination)
    preview.close()
    print("  Saved:", destination.name)
    
print("Validation inference checkpoint: PASS")