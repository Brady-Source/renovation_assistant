import sys

import torch
import torchvision

# ===== Reports the evironment and stops id CUDA is not available =====
print("Python executable:", sys.executable)
print("PyTorch:", torch.__version__)
print("Torchvision:", torchvision.__version__)
print("PyTorch CUDA runtime:", torch.version.cuda)
print("CUDA available:", torch.cuda.is_available())

if not torch.cuda.is_available():
    raise SystemExit("STOP: PyTorch cannot access CUDA.")

print("GPU:", torch.cuda.get_device_name(0))
print("Compute capability:", torch.cuda.get_device_capability(0))

#  ===== Testing the GPU calculation ======

# Allocate two small matrices on the GPU
left = torch.randn(512, 512, device="cuda")
right = torch.randn(512, 512, device="cuda")

# Execute the calculation and wait for the GPU to finish
result = left @ right
torch.cuda.synchronize()

assert torch.isfinite(result).all().item()
print("GPU matrix multiplication: PASS")

# ======== Testing Torchvision operation (important for object detection) =========
from torchvision.ops import nms

# Two overlapping boxes, with different confidence scores.
boxes = torch.tensor(
    [[0,0,20,20], [1,1,21,21]],
    dtype = torch.float32,
    device = "cuda",
)
scores = torch.tensor([0.9, 0.8], device = "cuda")

# Non-max suppression should retain the higher-scoring box.
kept = nms(boxes, scores, iou_threshold = 0.5)
torch.cuda.synchronize()

assert kept.cpu().tolist() == [0]
print("Torchvision GPU NMS: PASS")
