import csv
import json
import random
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path

# ========= Read and check the manifest ==========
# Purpose: Prevent accidental duplicate records, overwriting, or repeatedly reshuffling a test set.
PROJECT = Path(__file__).resolve().parents[1]
FOLDER = PROJECT / "data/splits"
MANIFEST = FOLDER / "pilot_manifest.csv"
SEED = 42

with MANIFEST.open(newline="", encoding="utf-8-sig") as handle:
    reader = csv.DictReader(handle)
    columns = list(reader.fieldnames or [])
    rows = list(reader)

if len(rows) != 13:
    raise SystemExit(f"Expected 13 manifest rows; found {len(rows)}.")

if len({row["sample_id"] for row in rows}) != len(rows):
    raise SystemExit("Duplicate sample IDs found.")

if any(row.get("split", "").strip() for row in rows):
    raise SystemExit("Splits already exist. Refusing to reshuffle them.")

for name in ("train", "val", "test"):
    if (FOLDER / f"pilot_{name}.csv").exists():
        raise SystemExit(f"pilot_{name}.csv already exists.")

if "group_verified" not in columns:
    columns.append("group_verified")
    
# =========== Verify targets and review ===========
# Purpose: Check the actual annotation files, not just trust the CSV counts.
positive_rows = []
negative_rows = []

for row in rows:
    image_path = PROJECT / row["image_path"]
    annotation_path = PROJECT / row["annotation_path"]

    if not image_path.is_file() or not annotation_path.is_file():
        raise FileNotFoundError(f"Missing files for {row['sample_id']}")

    record = json.loads(annotation_path.read_text(encoding="utf-8"))
    box_count = len(record["boxes"])

    if box_count != len(record["labels"]):
        raise ValueError(f"Box/label mismatch: {row['sample_id']}")

    if box_count != int(row["box_count"]):
        raise ValueError(f"Manifest count mismatch: {row['sample_id']}")

    if box_count:
        positive_rows.append(row)
    else:
        negative_rows.append(row)

if (len(positive_rows), len(negative_rows)) != (8, 5):
    raise SystemExit("Expected 8 positive images and 5 negative images.")

unreviewed = [
    row for row in rows
    if row.get("overlay_reviewed", "").strip().lower() != "yes"
]

if unreviewed:
    print("Inspect all 13 previews under:")
    print(PROJECT / "data/processed/pilot_one_class/overlays")
    confirmation = input(
        "After checking the boxes and target-free images, type REVIEWED: "
    )
    if confirmation.strip() != "REVIEWED":
        raise SystemExit("Stopped without changing any files.")

    for row in rows:
        row["overlay_reviewed"] = "yes"
        
# ======== Verify targets and review =============
# Purpose: Check the actual annotation files, not just trust the CSV counts.
positive_rows = []
negative_rows = []

for row in rows:
    image_path = PROJECT / row["image_path"]
    annotation_path = PROJECT / row["annotation_path"]

    if not image_path.is_file() or not annotation_path.is_file():
        raise FileNotFoundError(f"Missing files for {row['sample_id']}")

    record = json.loads(annotation_path.read_text(encoding="utf-8"))
    box_count = len(record["boxes"])

    if box_count != len(record["labels"]):
        raise ValueError(f"Box/label mismatch: {row['sample_id']}")

    if box_count != int(row["box_count"]):
        raise ValueError(f"Manifest count mismatch: {row['sample_id']}")

    if box_count:
        positive_rows.append(row)
    else:
        negative_rows.append(row)

if (len(positive_rows), len(negative_rows)) != (8, 5):
    raise SystemExit("Expected 8 positive images and 5 negative images.")

unreviewed = [
    row for row in rows
    if row.get("overlay_reviewed", "").strip().lower() != "yes"
]

if unreviewed:
    print("Inspect all 13 previews under:")
    print(PROJECT / "data/processed/pilot_one_class/overlays")
    confirmation = input(
        "After checking the boxes and target-free images, type REVIEWED: "
    )
    if confirmation.strip() != "REVIEWED":
        raise SystemExit("Stopped without changing any files.")

    for row in rows:
        row["overlay_reviewed"] = "yes"

# ========== Assign groups and splits ===========
# Purpose: Produce the planned balance:
# | Split      | Positive | Negative | Total |
# | ---------- | -------- | -------- | ----- |
# | Training   | 6        | 3        | 9     |
# | Validation | 1        | 1        | 2     |
# | Test       | 1        | 1        | 2     |
# Based on your confirmation that the photographed sections are separate.
ordered_rows = (
    sorted(positive_rows, key=lambda row: row["sample_id"])
    + sorted(negative_rows, key=lambda row: row["sample_id"])
)

for number, row in enumerate(ordered_rows, start=1):
    row["group_id"] = f"wall_area_{number:02d}"
    row["group_verified"] = "yes"
    row["split"] = "train"

# Shuffle each category once using a fixed seed.
rng = random.Random(SEED)

positive_rows.sort(key=lambda row: row["sample_id"])
negative_rows.sort(key=lambda row: row["sample_id"])

rng.shuffle(positive_rows)
rng.shuffle(negative_rows)

# Reserve one positive and one negative for each held-out split.
positive_rows[0]["split"] = "val"
negative_rows[0]["split"] = "val"

positive_rows[1]["split"] = "test"
negative_rows[1]["split"] = "test"

# Explicitly check that no group crosses split boundaries.
group_splits = {}

for row in rows:
    group_splits.setdefault(row["group_id"], set()).add(row["split"])

if any(len(splits) != 1 for splits in group_splits.values()):
    raise ValueError("A physical group appears in multiple splits.")

# ========== Save the frozen split files ===========
# Purpose: Save the assignments so training and evaluation use the same fixed records.
def write_csv(destination, selected_rows):
    temporary = destination.with_suffix(".tmp")

    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(selected_rows)

    temporary.replace(destination)


timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
backup = FOLDER / f"pilot_manifest.before_split_{timestamp}.csv"
shutil.copy2(MANIFEST, backup)

for name in ("train", "val", "test"):
    selected = [row for row in rows if row["split"] == name]
    write_csv(FOLDER / f"pilot_{name}.csv", selected)

    positives = sum(int(row["box_count"]) > 0 for row in selected)
    negatives = len(selected) - positives

    print(
        f"{name}: {len(selected)} images, "
        f"{positives} positive, {negatives} negative"
    )

write_csv(MANIFEST, rows)

print("Random seed:", SEED)
print("Manifest backup:", backup)
print("Pilot split checkpoint: PASS")