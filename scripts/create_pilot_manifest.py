import csv
import json
from pathlib import Path

# ========== Create a grouping manifest ===========
# Purpose: Record grouping and review decisions without modifying images or annotations.
PROJECT = Path(__file__).resolve().parents[1]
DATASET = PROJECT / "data/processed/pilot_one_class"
DESTINATION = PROJECT / "data/splits/pilot_manifest.csv"

annotations = sorted((DATASET / "annotations").glob("*.json"))
if not annotations:
    raise SystemExit("No processed annotations found.")

DESTINATION.parent.mkdir(parents=True, exist_ok=True)

if DESTINATION.exists():
    raise SystemExit(
        "Manifest already exists. Edit it rather than overwriting your work."
    )

columns = [
    "sample_id",
    "image_path",
    "annotation_path",
    "box_count",
    "group_id",
    "overlay_reviewed",
    "split",
]

with DESTINATION.open("x", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=columns)
    writer.writeheader()

    for annotation in annotations:
        record = json.loads(annotation.read_text(encoding="utf-8"))
        image = DATASET / record["image"]

        writer.writerow({
            "sample_id": annotation.stem,
            "image_path": image.relative_to(PROJECT).as_posix(),
            "annotation_path": annotation.relative_to(PROJECT).as_posix(),
            "box_count": len(record["boxes"]),
            "group_id": "",
            "overlay_reviewed": "no",
            "split": "",
        })

print("Manifest rows:", len(annotations))
print("Saved:", DESTINATION)