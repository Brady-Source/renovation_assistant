import argparse
import time
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageOps
from torchvision.models import detection

# ======== Load one image ==========
# Purpose: Read the photo and establish consistent orientation and image coordinates.
parser = argparse.ArgumentParser()
parser.add_argument("--image", type = Path, required = True)
args = parser.parse_args()

if not args.image.is_file():
    raise SystemExit(f"Image not found: {args.image}")

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check your active environment.")

# Apply the camera orientation before creating coordinates.
with Image.open(args.image) as source:
    image = ImageOps.exif_transpose(source).convert("RGB")
    
# Limit this feasibility test's input size, preserving aspect ratio.
image.thumbnail((1600, 1600))
print("Pilot image size:", image.size)

# ========= Load pretrained faster R-CNN =========
# Purpose: Load a pretrained detector with conservative pilot image dimensions. Torchvision supplies the weights’ preprocessing and category names.
weights = detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1

model = detection.fasterrcnn_resnet50_fpn(
    weights = weights,
    min_size = 640,
    max_size = 960,
)
model = model.to("cuda")
model.eval()

# Use the preprocessing associated with these pretrained weights.
preprocess = weights.transforms()
input_tensor = preprocess(image).to("cuda")

category_names = weights.meta["categories"]
print("Model loaded on:", next(model.parameters()).device)

# Initialize model execution paths before measuring repeated inference.
# Purpose: Separate startup effects from repeated inference. Deleting the temporary output avoids retaining its GPU tensors.
print("Warming up the detector...")

with torch.inference_mode():
    for _ in range(3):
        warmup_output = model([input_tensor])
        del warmup_output

torch.cuda.synchronize()

# Keep the same model, image, and resolution for every measurement.
# Purpose: Measure repeated model execution. Synchronization ensures the timer waits for GPU work rather than measuring only how quickly Python submits it.
durations = []

with torch.inference_mode():
    for run_number in range(1, 6):
        torch.cuda.synchronize()
        start = time.perf_counter()

        timed_output = model([input_tensor])

        torch.cuda.synchronize()
        seconds = time.perf_counter() - start
        durations.append(seconds)

        del timed_output
        print(f"Warm run {run_number}: {seconds:.3f} seconds")

median_seconds = sorted(durations)[len(durations) // 2]
print(f"Median warmed-up forward pass: {median_seconds:.3f} seconds")

# ======= Run and visualize predictions ========
# Purpose: Measure this first model forward pass and its peak PyTorch allocation.

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

started = time.perf_counter()

with torch.inference_mode():
    prediction = model([input_tensor])[0]
    
# Wait for GPU work before stopping the timer.
torch.cuda.synchronize()
elapsed = time.perf_counter() - started

peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

# Move to CPU for visualization.
prediction = {
    name: tensor.cpu()
    for name, tensor in prediction.items()
}

print(f"Additional warmed-up forward pass: {elapsed:.3f} seconds")
print(f"Peak PyTorch allocated GPU memory: {peak_mib:.1f} MiB")

# Display setting for this pilot.
# Purpose: Make predictions inspectable instead of merely confirming the script didn’t crash.

display_threshold = 0.50
canvas = image.copy()
drawing = ImageDraw.Draw(canvas)
count = 0

for box, label, score in zip(
    prediction["boxes"],
    prediction["labels"],
    prediction["scores"],
):
    confidence = score.item()
    if confidence < display_threshold:
        continue

    coordinates = box.tolist()
    category = category_names[label.item()]
    caption = f"{category}: {confidence:.2f}"
    
    drawing.rectangle(coordinates, outline="red", width=3)
    drawing.text(
        (coordinates[0], max(0, coordinates[1] - 14)),
        caption,
        fill="red",
    )
    print(caption)
    count += 1

destination = Path("outputs/detections/pilot_prediction.png")
destination.parent.mkdir(parents=True, exist_ok=True)
canvas.save(destination)

print("Displayed detections:", count)
print("Saved:", destination.resolve())