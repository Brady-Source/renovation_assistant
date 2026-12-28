import csv
import json
from pathlib import Path
import argparse

import torch
from torchvision.ops import box_iou

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["full", "tiled"], required=True)
args = parser.parse_args()

PROJECT = Path(__file__).resolve().parents[1]
PREDICTIONS = (
    PROJECT
    / f"outputs/detections/validation_clean10ep_{args.mode}"
)
MANIFEST = PROJECT / "data/splits/pilot_val.csv"
OUTPUT = (
    PROJECT
    / f"outputs/metrics/validation_clean10ep_{args.mode}_fixed.json"
)

CONFIDENCE_THRESHOLD = 0.25
IOU_THRESHOLD = 0.50

if OUTPUT.exists():
    raise SystemExit(f"Results already exist: {OUTPUT}")

with MANIFEST.open(newline="", encoding="utf-8-sig") as handle:
    rows = list(csv.DictReader(handle))

if len(rows) != 2 or len({row["sample_id"] for row in rows}) != 2:
    raise ValueError("Expected two unique validation samples.")

if any(row["split"] != "val" for row in rows):
    raise ValueError("Manifest contains a non-validation sample.")

def evaluate_image(truth, prediction):
    all_labels = truth["labels"] + prediction["labels"]
    if any(label != 1 for label in all_labels):
        raise ValueError("This evaluator supports only target class 1.")

    targets = torch.tensor(
        truth["boxes"], dtype=torch.float32
    ).reshape(-1, 4)

    boxes = torch.tensor(
        prediction["boxes"], dtype=torch.float32
    ).reshape(-1, 4)

    scores = torch.tensor(
        prediction["scores"], dtype=torch.float32
    )

    if len(boxes) != len(scores) or len(scores) != len(prediction["labels"]):
        raise ValueError("Prediction boxes, scores, and labels disagree.")

    keep = scores >= CONFIDENCE_THRESHOLD
    boxes = boxes[keep]
    scores = scores[keep]

    overlaps = box_iou(boxes, targets)
    matched_targets = set()
    details = []

    # Higher-confidence predictions get first opportunity to match.
    for index in scores.argsort(descending=True).tolist():
        available = [
            target_index
            for target_index in range(len(targets))
            if target_index not in matched_targets
        ]

        best_overlap = (
            overlaps[index].max().item() if len(targets) else 0.0
        )
        status = "FP"

        if available:
            candidate = max(
                available,
                key=lambda target_index: overlaps[index, target_index].item(),
            )

            if overlaps[index, candidate].item() >= IOU_THRESHOLD:
                matched_targets.add(candidate)
                status = "TP"

        details.append({
            "score": scores[index].item(),
            "best_iou_any_target": best_overlap,
            "status": status,
        })

    counts = {
        "TP": len(matched_targets),
        "FP": len(boxes) - len(matched_targets),
        "FN": len(targets) - len(matched_targets),
    }

    return counts, details, len(targets) == 0

totals = {"TP": 0, "FP": 0, "FN": 0}
image_results = {}
negative_images = 0
negative_false_positives = 0

for row in rows:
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
        raise ValueError(f"Wrong inference mode for {sample_id}")

    if metadata.get("checkpoint") != "detector_pilot_clean10ep.pt":
        raise ValueError(f"Unexpected checkpoint for {sample_id}")

    if metadata.get("score_floor", 1.0) > CONFIDENCE_THRESHOLD:
        raise ValueError(
            f"Saved predictions omit scores needed for {sample_id}"
        )

    counts, details, is_negative = evaluate_image(truth, prediction)

    for name in totals:
        totals[name] += counts[name]

    if is_negative:
        negative_images += 1
        negative_false_positives += counts["FP"]

    image_results[sample_id] = {
        "counts": counts,
        "predictions": details,
    }

    print(f"\n{sample_id}: {counts}")
    for item in details:
        print(
            f"  score={item['score']:.4f}, "
            f"best IoU={item['best_iou_any_target']:.4f}, "
            f"status={item['status']}"
        )
        
tp, fp, fn = totals["TP"], totals["FP"], totals["FN"]

precision = tp / (tp + fp) if tp + fp else None
recall = tp / (tp + fn) if tp + fn else None
f1 = 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else None

summary = {
    "confidence_threshold": CONFIDENCE_THRESHOLD,
    "iou_threshold": IOU_THRESHOLD,
    "counts": totals,
    "precision": precision,
    "recall": recall,
    "f1": f1,
    "negative_images": negative_images,
    "false_positives_per_negative_image": (
        negative_false_positives / negative_images
        if negative_images else None
    ),
    "images": image_results,
    "inference_mode": args.mode,
    "prediction_directory": PREDICTIONS.relative_to(PROJECT).as_posix(),
}

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
OUTPUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

print("\nTotals:", totals)
print("Precision:", precision)
print("Recall:", recall)
print("F1:", f1)
print("Saved:", OUTPUT)
print("Inference mode:", args.mode)
print(
    "False positives per negative image:",
    summary["false_positives_per_negative_image"],
)