import csv
import json
import shutil
from datetime import datetime
from pathlib import Path

from PIL import Image, ImageOps

# ==========  Check inputs and destinations ===========
# Purpose: Catch missing/corrupt images and prevent accidental overwriting or duplicate imports.
PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "data/raw/pilot_negatives"
DATASET = PROJECT / "data/processed/pilot_one_class"
MANIFEST = PROJECT / "data/splits/pilot_manifest.csv"

extensions = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
photos = sorted(
    path for path in SOURCE.iterdir()
    if path.is_file() and path.suffix.lower() in extensions
)

if len(photos) != 5:
    raise SystemExit(f"Expected 5 supported photographs; found {len(photos)}.")

with MANIFEST.open(newline="", encoding="utf-8-sig") as handle:
    reader = csv.DictReader(handle)
    columns = list(reader.fieldnames or [])
    rows = list(reader)

if any(row.get("split", "").strip() for row in rows):
    raise SystemExit("Splits already exist; review before adding data.")

if "group_verified" not in columns:
    columns.append("group_verified")

existing_ids = {row["sample_id"] for row in rows}
planned_ids = [f"negative_{photo.stem}" for photo in photos]

if len(set(planned_ids)) != len(planned_ids):
    raise SystemExit("Negative photographs have duplicate filename stems.")

for photo, sample_id in zip(photos, planned_ids):
    if sample_id in existing_ids:
        raise SystemExit(f"Sample already exists: {sample_id}")

    for folder, suffix in (
        ("images", ".png"),
        ("annotations", ".json"),
        ("overlays", ".png"),
    ):
        destination = DATASET / folder / f"{sample_id}{suffix}"
        if destination.exists():
            raise SystemExit(f"Refusing to overwrite: {destination}")

    # Decode every photograph before writing any dataset files.
    with Image.open(photo) as image:
        image.load()

print("Input checks passed.")

# ========== Add images and empty annotations ===========
# Purpose: Represent each target-free photograph explicitly without creating a nonexistent object.
for folder in ("images", "annotations", "overlays"):
    (DATASET / folder).mkdir(parents=True, exist_ok=True)

for number, (photo, sample_id) in enumerate(
    zip(photos, planned_ids), start=1
):
    with Image.open(photo) as original:
        image = ImageOps.exif_transpose(original).convert("RGB")

    width, height = image.size
    image.info.clear()

    image_path = DATASET / "images" / f"{sample_id}.png"
    annotation_path = DATASET / "annotations" / f"{sample_id}.json"

    image.save(image_path)

    record = {
        "image": f"images/{sample_id}.png",
        "width": width,
        "height": height,
        "boxes": [],
        "labels": [],
        "class_name": "drywall_hole_or_chip",
        "source_labels": [],
        "source_annotation": None,
        "source_image": photo.relative_to(PROJECT).as_posix(),
    }

    annotation_path.write_text(
        json.dumps(record, indent=2),
        encoding="utf-8",
    )

    # An unboxed preview lets you review the negative-image decision.
    image.thumbnail((1400, 1400))
    image.save(DATASET / "overlays" / f"{sample_id}.png")
    image.close()

    rows.append({
        "sample_id": sample_id,
        "image_path": image_path.relative_to(PROJECT).as_posix(),
        "annotation_path": annotation_path.relative_to(PROJECT).as_posix(),
        "box_count": 0,
        "group_id": f"candidate_negative_area_{number:02d}",
        "overlay_reviewed": "no",
        "split": "",
        "group_verified": "no",
    })

    print(f"ADDED: {sample_id} — no target boxes")
    
# =========== Save the updated manifest ============
# Purpose: Preserve your positive-image decisions while appending the new samples.
timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
backup = MANIFEST.with_name(
    f"pilot_manifest.before_negatives_{timestamp}.csv"
)
shutil.copy2(MANIFEST, backup)

temporary = MANIFEST.with_suffix(".tmp")
with temporary.open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)

temporary.replace(MANIFEST)

print("\nNegatives added:", len(photos))
print("Manifest rows:", len(rows))
print("Manifest backup:", backup)
print("Negative import checkpoint: PASS")