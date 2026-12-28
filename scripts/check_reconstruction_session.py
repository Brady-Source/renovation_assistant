import sys
from pathlib import Path

from PIL import Image, ImageDraw
from torchvision.transforms.functional import to_pil_image

# ========= Checking what DUSt3R actually sees ==========
# Purpose: Display the exact processed crops together. This does not load reconstruction weights, run alignment, or modify your original photographs.
PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT.parent / "dust3r"
sys.path.insert(0, str(UPSTREAM))

from dust3r.utils.image import load_images

SESSION = "room_01_session_02"
IMAGE_FOLDER = PROJECT / "data/raw/rooms" / SESSION
OUTPUT = (
    PROJECT / "outputs/diagnostics"
    / f"{SESSION}_224_inputs.png"
)

paths = [
    IMAGE_FOLDER / f"view_{number:02d}.jpg"
    for number in range(1, 9)
]

missing = [path.name for path in paths if not path.is_file()]
if missing:
    raise SystemExit(f"Missing photographs: {', '.join(missing)}")

# Use the same loader and resolution as the reconstruction pilot.
views = load_images([str(path) for path in paths], size=224)

tile_width = 224
tile_height = 250
sheet = Image.new(
    "RGB",
    (4 * tile_width, 2 * tile_height),
    color="white",
)
drawing = ImageDraw.Draw(sheet)

for index, view in enumerate(views):
    # Reverse the loader's [-1, 1] normalization for display.
    pixels = (
        (view["img"][0].cpu() + 1.0) / 2.0
    ).clamp(0.0, 1.0)

    thumbnail = to_pil_image(pixels)

    if thumbnail.size != (224, 224):
        raise ValueError(
            f"Unexpected processed size for {paths[index].name}: "
            f"{thumbnail.size}"
        )

    left = (index % 4) * tile_width
    top = (index // 4) * tile_height

    drawing.text(
        (left + 5, top + 6),
        paths[index].name,
        fill="black",
    )
    sheet.paste(thumbnail, (left, top + 26))

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
sheet.save(OUTPUT)

print("Processed photographs:", len(views))
print("Saved contact sheet:", OUTPUT)
print("Reconstruction input checkpoint: PASS")