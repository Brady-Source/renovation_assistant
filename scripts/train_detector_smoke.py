import csv
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.models import detection
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

# ========== IMPORTS ==========
# Purpose: Select the correct environment and protect an existing checkpoint from accidental overwriting.
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.defect_dataset import DefectDataset, collate_detection_batch

DATASET_ROOT = PROJECT / "data/processed/pilot_one_class"
TRAIN_MANIFEST = PROJECT / "data/splits/pilot_train.csv"
CHECKPOINT = PROJECT / "checkpoints/detector_pilot_smoke.pt"

if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable. Check your active environment.")

if CHECKPOINT.exists():
    raise SystemExit(
        f"Checkpoint already exists: {CHECKPOINT}\n"
        "Choose a new checkpoint name before another experiment."
    )

torch.manual_seed(42)

# =========== Load only training samples ============
# Purpose: The catalog knows about all 13 files, but the Subset permits this run to load only the nine IDs from pilot_train.csv.
with TRAIN_MANIFEST.open(newline="", encoding="utf-8-sig") as handle:
    train_rows = list(csv.DictReader(handle))

if len(train_rows) != 9:
    raise ValueError(f"Expected 9 training rows; found {len(train_rows)}.")

for row in train_rows:
    if row["split"] != "train":
        raise ValueError("A non-training row appears in the training manifest.")

    if (
        row["overlay_reviewed"].strip().lower() != "yes"
        or row["group_verified"].strip().lower() != "yes"
    ):
        raise ValueError(f"Unverified sample: {row['sample_id']}")

train_ids = [row["sample_id"] for row in train_rows]

if len(set(train_ids)) != len(train_ids):
    raise ValueError("Duplicate training sample IDs.")

catalog = DefectDataset(DATASET_ROOT)
index_by_id = {
    annotation.stem: index
    for index, annotation in enumerate(catalog.annotations)
}

train_indices = [index_by_id[sample_id] for sample_id in train_ids]
training_data = Subset(catalog, train_indices)

loader = DataLoader(
    training_data,
    batch_size=1,
    shuffle=True,
    num_workers=0,
    collate_fn=collate_detection_batch,
)

print("Training images:", len(training_data))
print("Training batches:", len(loader))

# ========== Configure the detector ===========
# Purpose: Use a conservative first training configuration.
weights = detection.FasterRCNN_ResNet50_FPN_Weights.COCO_V1

model = detection.fasterrcnn_resnet50_fpn(
    weights=weights,
    trainable_backbone_layers=0,
    min_size=512,
    max_size=768,
)

input_features = model.roi_heads.box_predictor.cls_score.in_features

model.roi_heads.box_predictor = FastRCNNPredictor(
    input_features,
    num_classes=2,
)

model = model.to("cuda")
model.train()

trainable_parameters = [
    parameter
    for parameter in model.parameters()
    if parameter.requires_grad
]

optimizer = torch.optim.SGD(
    trainable_parameters,
    lr=0.005,
    momentum=0.9,
    weight_decay=0.0005,
)

print(
    "Trainable parameters:",
    sum(parameter.numel() for parameter in trainable_parameters),
)

# ========= Run one training epoch ===========
# Purpose: Exercise the complete training step: calculate losses, compute gradients, and update trainable weights.
torch.cuda.synchronize()
torch.cuda.reset_peak_memory_stats()

started = time.perf_counter()
running_loss = 0.0

for step, (images, targets) in enumerate(loader, start=1):
    images = [image.to("cuda") for image in images]
    targets = [
        {name: value.to("cuda") for name, value in target.items()}
        for target in targets
    ]

    optimizer.zero_grad(set_to_none=True)

    # In training mode, the detector returns its component losses.
    component_losses = model(images, targets)
    total_loss = sum(component_losses.values())

    if not torch.isfinite(total_loss).item():
        raise RuntimeError(f"Non-finite training loss at step {step}.")

    total_loss.backward()
    optimizer.step()

    loss_value = total_loss.detach().item()
    running_loss += loss_value

    print(f"Step {step}/{len(loader)} — total loss: {loss_value:.4f}")

torch.cuda.synchronize()

elapsed = time.perf_counter() - started
mean_loss = running_loss / len(loader)
peak_mib = torch.cuda.max_memory_allocated() / (1024 ** 2)

print(f"Mean training loss: {mean_loss:.4f}")
print(f"Training-loop time: {elapsed:.2f} seconds")
print(f"Peak PyTorch allocated GPU memory: {peak_mib:.1f} MiB")

# =========== Save and run ===========
# This saves model weights and run metadata. It doesn’t save optimizer state, so it isn’t intended as an exact training-resume checkpoint.
CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)

torch.save(
    {
        "model_state_dict": model.state_dict(),
        "epochs_completed": 1,
        "class_names": ["background", "drywall_hole_or_chip"],
        "train_sample_ids": train_ids,
        "mean_training_loss": mean_loss,
        "min_size": 512,
        "max_size": 768,
        "torch_version": str(torch.__version__),
        "run_type": "engineering_smoke_test",
    },
    CHECKPOINT,
)

print("Saved:", CHECKPOINT)
print("Detector training checkpoint: PASS")
