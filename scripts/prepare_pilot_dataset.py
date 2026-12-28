import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageOps

# ======== Set up the preparation script =========
# Purpose: Preserve your originals and make the class policy explicit.
PROJECT = Path(__file__).resolve().parents[1]
SOURCE = PROJECT / "data/raw/pilot_training"
OUTPUT = PROJECT / "data/processed/pilot_one_class"

TARGET_LABELS = {"drywall-chip", "drywall-hole"}
OTHER_LABELS = {
    "drywall-dent",
    "drywall-hole-filled-sanded",
    "drywall-paint-damage",
    "drywall-crack",
}
TARGET_NAME = "drywall_hole_or_chip"

annotation_files = sorted(SOURCE.glob("*.json"))
if not annotation_files:
    raise SystemExit(f"No annotation JSON files found in {SOURCE}")

if OUTPUT.exists() and any(OUTPUT.iterdir()):
    raise SystemExit(
        f"Output directory is not empty: {OUTPUT}\n"
        "Choose a new output directory to avoid overwriting a previous run."
    )


def read_rgb(path):
    with Image.open(path) as original:
        return ImageOps.exif_transpose(original).convert("RGB")


prepared = []
excluded = []

# ========= Validate images and rectangles ==========
# Purpose: Catch missing images, unexpected labels, zero-area boxes, and coordinates outside the image.
for annotation_path in annotation_files:
    record = json.loads(annotation_path.read_text(encoding="utf-8"))

    image_path = (annotation_path.parent / record["imagePath"]).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Missing image: {image_path}")

    shapes = record.get("shapes", [])
    unknown = {
        shape["label"] for shape in shapes
    } - TARGET_LABELS - OTHER_LABELS

    if unknown:
        raise ValueError(
            f"{annotation_path.name}: unrecognized labels {sorted(unknown)}"
        )

    selected = [
        shape for shape in shapes
        if shape["label"] in TARGET_LABELS
    ]

    if not selected:
        excluded.append(annotation_path.name)
        continue

    image = read_rgb(image_path)
    width, height = image.size
    image.close()

    if (width, height) != (
        record["imageWidth"], record["imageHeight"]
    ):
        raise ValueError(
            f"{annotation_path.name}: image dimensions do not match JSON."
        )

    boxes = []
    source_labels = []

    for shape in selected:
        if shape.get("shape_type") != "rectangle":
            raise ValueError(
                f"{annotation_path.name}: target annotation is not a rectangle."
            )

        points = shape.get("points", [])
        if len(points) != 2 or any(len(point) != 2 for point in points):
            raise ValueError(f"{annotation_path.name}: malformed rectangle.")

        (xa, ya), (xb, yb) = points
        coordinates = [float(xa), float(ya), float(xb), float(yb)]

        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError(f"{annotation_path.name}: non-finite coordinates.")

        xa, ya, xb, yb = coordinates
        x1, x2 = sorted((xa, xb))
        y1, y2 = sorted((ya, yb))

        if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
            raise ValueError(
                f"{annotation_path.name}: invalid box {[x1, y1, x2, y2]}"
            )

        boxes.append([x1, y1, x2, y2])
        source_labels.append(shape["label"])

    prepared.append({
        "id": annotation_path.stem,
        "source_image": image_path,
        "width": width,
        "height": height,
        "boxes": boxes,
        "source_labels": source_labels,
        "source_annotation": annotation_path.name,
    })

if not prepared:
    raise SystemExit("No eligible target annotations were found.")

print("Validation passed. Writing processed copies...")

# ========= Save copies and overlays ===========
# Purpose: Create a simple detection format we can load into PyTorch next.
for directory in ("images", "annotations", "overlays"):
    (OUTPUT / directory).mkdir(parents=True, exist_ok=True)

for item in prepared:
    sample_id = item["id"]
    image = read_rgb(item["source_image"])

    # Avoid carrying source metadata into the generated image.
    image.info.clear()
    image.save(OUTPUT / "images" / f"{sample_id}.png")

    normalized = {
        "image": f"images/{sample_id}.png",
        "width": item["width"],
        "height": item["height"],
        "boxes": item["boxes"],
        "labels": [1] * len(item["boxes"]),
        "class_name": TARGET_NAME,
        "source_labels": item["source_labels"],
        "source_annotation": item["source_annotation"],
    }

    destination = OUTPUT / "annotations" / f"{sample_id}.json"
    destination.write_text(
        json.dumps(normalized, indent=2),
        encoding="utf-8",
    )

    # Resize only the overlay preview, not the training image.
    preview = image.copy()
    preview.thumbnail((1400, 1400))
    scale_x = preview.width / image.width
    scale_y = preview.height / image.height
    drawing = ImageDraw.Draw(preview)

    for number, (x1, y1, x2, y2) in enumerate(item["boxes"], start=1):
        scaled = [
            x1 * scale_x, y1 * scale_y,
            x2 * scale_x, y2 * scale_y,
        ]
        drawing.rectangle(scaled, outline="red", width=3)
        drawing.text(
            (scaled[0], max(0, scaled[1] - 14)),
            f"#{number}",
            fill="red",
        )

    preview.save(OUTPUT / "overlays" / f"{sample_id}.png")
    print(f"KEPT: {sample_id} — {len(item['boxes'])} boxes")

    preview.close()
    image.close()

print("\nExcluded images with no selected targets:")
for name in excluded:
    print(" ", name)

print("\nRetained images:", len(prepared))
print("Retained boxes:", sum(len(item["boxes"]) for item in prepared))
print("Excluded annotations:", len(excluded))
print("Output:", OUTPUT)