import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
from PIL import ImageDraw
from torchvision.models import detection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.transforms.functional import to_pil_image

# Purpose: Select the inference method without changing the model or overwriting earlier results.
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.defect_dataset import DefectDataset
from src.tiled_inference import predict_tiled

parser = argparse.ArgumentParser()
parser.add_argument("--mode", choices=["full", "tiled"], required=True)
args = parser.parse_args()

CHECKPOINT_PATH = PROJECT / "checkpoints/detector_pilot_clean10ep.pt"
VAL_MANIFEST = PROJECT / "data/splits/pilot_val.csv"
OUTPUT = PROJECT / f"outputs/detections/validation_clean10ep_{args.mode}"

DISPLAY_THRESHOLD = 0.25
SCORE_FLOOR = 0.01
MAX_DETECTIONS = 100

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable.")

if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise SystemExit(f"Output directory is not empty: {OUTPUT}")

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location="cpu",
    weights_only=True,
)

with VAL_MANIFEST.open(newline="", encoding="utf-8-sig") as handle:
    rows = list(csv.DictReader(handle))

val_ids = [row["sample_id"] for row in rows]

if len(rows) != 2 or len(set(val_ids)) != 2:
    raise ValueError("Expected two unique validation samples.")

if any(row["split"] != "val" for row in rows):
    raise ValueError("A non-validation sample appears in the manifest.")

if set(val_ids) & set(checkpoint["train_sample_ids"]):
    raise ValueError("Validation IDs overlap the checkpoint's training IDs.")

# ========== Restore the shared model ==========
# Purpose: Keep the detector architecture, saved weights, and internal resizing identical between methods.
network = detection.fasterrcnn_resnet50_fpn(
    weights=detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1,
    trainable_backbone_layers=0,
    min_size=checkpoint["min_size"],
    max_size=checkpoint["max_size"],
    box_score_thresh=SCORE_FLOOR,
    box_detections_per_img=MAX_DETECTIONS,
)

features = network.roi_heads.box_predictor.cls_score.in_features
network.roi_heads.box_predictor = FastRCNNPredictor(
    features,
    num_classes=len(checkpoint["class_names"]),
)

network.load_state_dict(checkpoint["model_state_dict"], strict=True)
network = network.to("cuda")
network.eval()

catalog = DefectDataset(PROJECT / "data/processed/pilot_one_class")
index_by_id = {
    annotation.stem: index
    for index, annotation in enumerate(catalog.annotations)
}

OUTPUT.mkdir(parents=True, exist_ok=True)

# ========== Method-selection function ===========
@torch.inference_mode()
def run_prediction(image):
    if args.mode == "tiled":
        return predict_tiled(
            network,
            image,
            device="cuda",
            tile_size=1024,
            overlap=256,
            score_floor=SCORE_FLOOR,
            merge_iou=0.50,
            max_detections=MAX_DETECTIONS,
        )

    result = network([image.to("cuda")])[0]

    result = {
        name: value.cpu()
        for name, value in result.items()
    }

    return result, {"tile_count": 1}

# ========== Predict, measure, and save ==============
# Purpose: Save predictions before the display filter and record preliminary resource measurements. CUDA synchronization makes the timer wait for GPU work to finish.
print("Mode:", args.mode)
print("Checkpoint epochs:", checkpoint["epochs_completed"])

for row in rows:
    sample_id = row["sample_id"]
    image, target = catalog[index_by_id[sample_id]]

    # Warm up this inference method; discard this result.
    run_prediction(image)
    torch.cuda.synchronize()

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()

    prediction, metadata = run_prediction(image)

    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

    keep = prediction["scores"] >= DISPLAY_THRESHOLD

    metadata.update({
        "mode": args.mode,
        "checkpoint": CHECKPOINT_PATH.name,
        "min_size": checkpoint["min_size"],
        "max_size": checkpoint["max_size"],
        "inference_seconds": elapsed,
        "peak_allocated_mib": peak_mib,
        "score_floor": SCORE_FLOOR,
        "max_detections": MAX_DETECTIONS,
    })

    report = {
        name: value.tolist()
        for name, value in prediction.items()
    }
    report["display_threshold"] = DISPLAY_THRESHOLD
    report["metadata"] = metadata

    (OUTPUT / f"{sample_id}_predictions.json").write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print(
        f"{sample_id}: "
        f"GT={len(target['boxes'])}, "
        f"displayed={int(keep.sum().item())}, "
        f"tiles={metadata['tile_count']}, "
        f"time={elapsed:.3f}s, "
        f"peak={peak_mib:.1f}MiB"
    )
    preview = to_pil_image(image)
    original_width, original_height = preview.size
    preview.thumbnail((1400, 1400))

    scale_x = preview.width / original_width
    scale_y = preview.height / original_height
    drawing = ImageDraw.Draw(preview)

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

    preview.save(OUTPUT / f"{sample_id}_validation.png")
    preview.close()
    
print("Saved results:", OUTPUT)
print("Validation inference comparison checkpoint: PASS")