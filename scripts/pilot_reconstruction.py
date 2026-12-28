import sys
import time
from pathlib import Path

import torch
from huggingface_hub import model_info

# ======== Load photographs ==========
# Purpose: Locate the upstream code reliably and preprocess both photographs for the selected checkpoint.
PROJECT = Path(__file__).resolve().parents[1]
UPSTREAM = PROJECT.parent / "dust3r"

if not (UPSTREAM / "dust3r" / "model.py").is_file():
    raise SystemExit(f"DUSt3R source not found under: {UPSTREAM}")

# Import from the separately cloned upstream repository.
sys.path.insert(0, str(UPSTREAM))

from dust3r.model import AsymmetricCroCo3DStereo
from dust3r.utils.image import load_images
from dust3r.image_pairs import make_pairs
from dust3r.inference import inference

paths = [
    PROJECT / "data/raw/rooms/room_01/view_01.jpg",
    PROJECT / "data/raw/rooms/room_01/view_02.jpg",
]

for path in paths:
    if not path.is_file():
        raise SystemExit(f"Missing photograph: {path}")

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable in this environment.")

views = load_images([str(path) for path in paths], size=224)

for index, view in enumerate(views, start=1):
    print(f"View {index} tensor shape:", tuple(view["img"].shape))

# ========== Load the official checkpoint ============
# Purpose: Load pretrained weights and record which revision produced your results. The official repository provides this checkpoint in Safetensors format.
checkpoint_id = "naver/DUSt3R_ViTLarge_BaseDecoder_224_linear"

# Resolve and record the exact model repository revision.
revision = model_info(checkpoint_id).sha
docs = PROJECT / "docs"
docs.mkdir(parents=True, exist_ok=True)

(docs / "dust3r-checkpoint-revision.txt").write_text(
    f"Model: {checkpoint_id}\nRevision: {revision}\n",
    encoding="utf-8",
)

print("Checkpoint:", checkpoint_id)
print("Revision:", revision)
print("Loading model; the first run may download weights...")

network = AsymmetricCroCo3DStereo.from_pretrained(
    checkpoint_id,
    revision=revision,
)
network = network.to("cuda")
network.eval()

print("Model device:", next(network.parameters()).device)

# ========== Run paired inference ===========
# Purpose: Check that the model executes and returns prediction tensors. DUSt3R’s documented workflow then uses alignment to construct a scene.
# Use both image orders for this two-view feasibility test.
pairs = make_pairs(
    views,
    scene_graph="complete",
    prefilter=None,
    symmetrize=True,
)
print("Directed image pairs:", len(pairs))

torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()
started = time.perf_counter()

with torch.no_grad():
    result = inference(
        pairs,
        network,
        device="cuda",
        batch_size=1,
    )

torch.cuda.synchronize()
seconds = time.perf_counter() - started
peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

print(f"First paired-inference time: {seconds:.3f} seconds")
print(f"Peak PyTorch allocated GPU memory: {peak_mib:.1f} MiB")

# Inspect returned predictions without dumping large tensors.
for section in ("pred1", "pred2"):
    print(f"{section} outputs:")
    for name, value in result[section].items():
        if isinstance(value, torch.Tensor):
            print(f"  {name}: shape={tuple(value.shape)}")

print("Two-view inference checkpoint: PASS")

# ======== Convert predictions into a scene ==========
# Purpose: Obtain scene-space points, corresponding RGB values, and confidence masks. The confidence-threshold conversion follows the upstream demo approach.
from dust3r.cloud_opt import global_aligner, GlobalAlignerMode
from dust3r.utils.device import to_numpy

print("Constructing the two-view scene...")

scene = global_aligner(
    result,
    device="cuda",
    mode=GlobalAlignerMode.PairViewer,
)

# Convert the display threshold into the scene's confidence scale.
raw_confidence_threshold = 3.0
threshold_tensor = torch.tensor(raw_confidence_threshold)
scene.min_conf_thr = scene.conf_trf(threshold_tensor).item()

point_maps = to_numpy(scene.get_pts3d())
color_maps = to_numpy(scene.imgs)
confidence_masks = to_numpy(scene.get_masks())

print("Scene pointmaps:", len(point_maps))
print("Raw confidence threshold:", raw_confidence_threshold)

# ======= Export the colored points =========
# Purpose: Filter invalid or low-confidence points and export a colored .ply file.
import numpy as np
import trimesh

point_chunks = []
color_chunks = []

for view_number, (points, colors, mask) in enumerate(
    zip(point_maps, color_maps, confidence_masks),
    start=1,
):
    points = np.asarray(points)
    colors = np.asarray(colors)
    mask = np.asarray(mask, dtype=bool)

    # Every mask entry and color must correspond to the same 3D point.
    if points.shape != colors.shape or points.shape[:2] != mask.shape:
        raise ValueError(f"Shape mismatch in scene view {view_number}")

    valid = (
        mask
        & np.isfinite(points).all(axis=-1)
        & np.isfinite(colors).all(axis=-1)
    )

    retained = int(valid.sum())
    print(f"View {view_number}: retained {retained}/{valid.size} points")

    if retained:
        point_chunks.append(points[valid])
        color_chunks.append(colors[valid])

if not point_chunks:
    raise SystemExit(
        "No valid points survived filtering. Inspect inputs and confidence."
    )

vertices = np.concatenate(point_chunks, axis=0)

# Scene colors are floating-point RGB; PLY colors use byte values here.
rgb = np.concatenate(color_chunks, axis=0)
rgb_bytes = np.rint(np.clip(rgb, 0.0, 1.0) * 255).astype(np.uint8)

output_dir = PROJECT / "outputs/pointclouds"
output_dir.mkdir(parents=True, exist_ok=True)

cloud = trimesh.points.PointCloud(
    vertices=vertices,
    colors=rgb_bytes,
)

ply_path = output_dir / "room_01_two_view_224.ply"
cloud.export(str(ply_path))

print("Total exported points:", len(vertices))
print("Saved point cloud:", ply_path)

# ========== Save a visual preview ===========
# Purpose: Create a quick visual check without opening a GUI.
import matplotlib

# Save a figure without requiring a WSL desktop window.
matplotlib.use("Agg")

import matplotlib.pyplot as plt

# Subsample only the preview; the PLY retains all exported points.
sample_count = min(12000, len(vertices))
indices = np.linspace(
    0,
    len(vertices) - 1,
    num=sample_count,
    dtype=int,
)

preview_points = vertices[indices]
preview_colors = rgb_bytes[indices] / 255.0

figure = plt.figure(figsize=(10, 8))
axes = figure.add_subplot(111, projection="3d")

axes.scatter(
    preview_points[:, 0],
    preview_points[:, 1],
    preview_points[:, 2],
    c=preview_colors,
    s=1,
    depthshade=False,
)

# Preserve coordinate proportions rather than stretching each axis equally.
extent = np.ptp(vertices, axis=0)
axes.set_box_aspect(np.maximum(extent, 1e-6))
axes.view_init(elev=15, azim=-60)

axes.set_title("Two-view reconstruction: arbitrary scale")
axes.set_xlabel("X")
axes.set_ylabel("Y")
axes.set_zlabel("Z")

preview_path = output_dir / "room_01_two_view_224_preview.png"
figure.savefig(preview_path, dpi=160, bbox_inches="tight")
plt.close(figure)

print("Saved preview:", preview_path)
print("Point-cloud export checkpoint: PASS")

# ========== Save the exact model views ===========
# Purpose: Inspect the actual image content behind the pointmaps—not assume it matches the full smartphone photographs.
diagnostic_dir = PROJECT / "outputs/diagnostics"
diagnostic_dir.mkdir(parents=True, exist_ok=True)

figure, panels = plt.subplots(
    1,
    len(color_maps),
    figsize=(10, 5),
    squeeze=False,
)

for index, (colors, mask) in enumerate(
    zip(color_maps, confidence_masks),
):
    panel = panels[0, index]

    # These are the processed RGB images associated with the scene.
    panel.imshow(np.clip(np.asarray(colors), 0.0, 1.0))

    retained_percent = np.asarray(mask, dtype=bool).mean() * 100
    panel.set_title(
        f"Processed view {index + 1}\n"
        f"Confidence mask retains {retained_percent:.1f}%"
    )
    panel.axis("off")

figure.tight_layout()

diagnostic_path = diagnostic_dir / "room_01_processed_views.png"
figure.savefig(diagnostic_path, dpi=160)
plt.close(figure)

print("Saved processed-view comparison:", diagnostic_path)