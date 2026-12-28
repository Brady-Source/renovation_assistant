import argparse
import csv
import json
from pathlib import Path

import numpy as np
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

# ========== Configure the AP50 evaluator ===========
# Purpose: Read only validation records and convert our corner-coordinate boxes into COCO’s position-and-size format.
parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["full", "tiled"], required=True)
args = parser.parse_args()

PROJECT = Path(__file__).resolve().parents[1]
PREDICTIONS = (
    PROJECT / f"outputs/detections/validation_clean10ep_{args.mode}"
)
MANIFEST = PROJECT / "data/splits/pilot_val.csv"
OUTPUT = (
    PROJECT / f"outputs/metrics/validation_clean10ep_{args.mode}_ap50.json"
)

if OUTPUT.exists():
    raise SystemExit(f"Results already exist: {OUTPUT}")

with MANIFEST.open(newline="", encoding="utf-8-sig") as handle:
    rows = list(csv.DictReader(handle))

if len(rows) != 2 or len({row["sample_id"] for row in rows}) != 2:
    raise ValueError("Expected two unique validation samples.")

if any(row["split"] != "val" for row in rows):
    raise ValueError("Manifest contains a non-validation sample.")


def coco_box(box):
    x1, y1, x2, y2 = map(float, box)

    if not np.isfinite([x1, y1, x2, y2]).all():
        raise ValueError("Non-finite box coordinates.")

    if x2 <= x1 or y2 <= y1:
        raise ValueError("Box has non-positive width or height.")

    return [x1, y1, x2 - x1, y2 - y1]

# =========== Build the evaluation records ===========
# Purpose: Include both validation images—including the negative image—in the same evaluation.
coco_data = {
    "info": {"description": "Local drywall detector validation pilot"},
    "licenses": [],
    "images": [],
    "annotations": [],
    "categories": [{"id": 1, "name": "drywall_hole_or_chip"}],
}

detections = []

for image_id, row in enumerate(rows, start=1):
    sample_id = row["sample_id"]

    truth = json.loads(
        (PROJECT / row["annotation_path"]).read_text(encoding="utf-8")
    )
    prediction = json.loads(
        (PREDICTIONS / f"{sample_id}_predictions.json").read_text(
            encoding="utf-8"
        )
    )

    metadata = prediction.get("metadata", {})

    if metadata.get("mode") != args.mode:
        raise ValueError(f"Wrong inference mode: {sample_id}")

    if metadata.get("checkpoint") != "detector_pilot_clean10ep.pt":
        raise ValueError(f"Wrong checkpoint: {sample_id}")

    if (
        metadata.get("score_floor") != 0.01
        or metadata.get("max_detections") != 100
    ):
        raise ValueError(f"Unexpected prediction settings: {sample_id}")

    if len(truth["boxes"]) != len(truth["labels"]):
        raise ValueError(f"Ground-truth length mismatch: {sample_id}")

    if not (
        len(prediction["boxes"])
        == len(prediction["scores"])
        == len(prediction["labels"])
    ):
        raise ValueError(f"Prediction length mismatch: {sample_id}")

    if any(
        label != 1
        for label in truth["labels"] + prediction["labels"]
    ):
        raise ValueError("This experiment expects only class 1.")

    coco_data["images"].append({
        "id": image_id,
        "file_name": truth["image"],
        "width": truth["width"],
        "height": truth["height"],
    })

    for box in truth["boxes"]:
        converted = coco_box(box)

        coco_data["annotations"].append({
            "id": len(coco_data["annotations"]) + 1,
            "image_id": image_id,
            "category_id": 1,
            "bbox": converted,
            "area": converted[2] * converted[3],
            "iscrowd": 0,
        })

    for box, score in zip(
        prediction["boxes"], prediction["scores"]
    ):
        detections.append({
            "image_id": image_id,
            "category_id": 1,
            "bbox": coco_box(box),
            "score": float(score),
        })
        
# =========== Calculate, save, and run =========
if not coco_data["annotations"]:
    raise ValueError("AP is undefined here without ground-truth objects.")

if detections:
    ground_truth = COCO()
    ground_truth.dataset = coco_data
    ground_truth.createIndex()

    predicted = ground_truth.loadRes(detections)

    evaluator = COCOeval(ground_truth, predicted, iouType="bbox")
    evaluator.params.imgIds = [
        image["id"] for image in coco_data["images"]
    ]
    evaluator.params.catIds = [1]
    evaluator.params.iouThrs = np.array([0.50])
    evaluator.params.maxDets = [1, 10, 100]

    evaluator.evaluate()
    evaluator.accumulate()

    # Dimensions: IoU, recall, category, area range, detection limit.
    precision = evaluator.eval["precision"][0, :, 0, 0, 2]
    valid_precision = precision[precision >= 0]

    if not valid_precision.size:
        raise RuntimeError("The evaluator returned no valid precision values.")

    ap50 = float(valid_precision.mean())
else:
    ap50 = 0.0

summary = {
    "inference_mode": args.mode,
    "checkpoint": "detector_pilot_clean10ep.pt",
    "class_name": "drywall_hole_or_chip",
    "iou_threshold": 0.50,
    "recall_points": 101,
    "prediction_score_floor": 0.01,
    "max_detections_per_image": 100,
    "validation_images": len(rows),
    "ground_truth_objects": len(coco_data["annotations"]),
    "returned_predictions": len(detections),
    "ap50": ap50,
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("\nInference mode:", args.mode)
print("Validation images:", len(rows))
print("Ground-truth objects:", len(coco_data["annotations"]))
print(f"AP50: {ap50:.4f}")
print("Saved:", OUTPUT)