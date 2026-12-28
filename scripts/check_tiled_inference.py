import sys
from pathlib import Path

import torch

# =========== Test coordinate handling =============
# Purpose: Catch missing offsets and broken merging without loading a checkpoint or using the GPU.
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.tiled_inference import axis_starts, predict_tiled


# Check that crop positions cover the image without gaps.
for length in (128, 2252, 4000):
    starts = axis_starts(length, tile_size=1024, overlap=256)

    assert starts[0] == 0
    assert starts[-1] + min(1024, length) == length
    assert all(
        following - previous <= 768
        for previous, following in zip(starts, starts[1:])
    )

print("Tile coverage: PASS")


class FakeDetector(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0

    def forward(self, images):
        # The second crop starts 64 pixels to the right.
        coordinates = (
            [80, 40, 100, 60]
            if self.calls == 0
            else [16, 40, 36, 60]
        )
        score = 0.9 if self.calls == 0 else 0.8
        self.calls += 1

        return [{
            "boxes": torch.tensor([coordinates], dtype=torch.float32),
            "scores": torch.tensor([score], dtype=torch.float32),
            "labels": torch.tensor([1], dtype=torch.int64),
        }]


image = torch.zeros((3, 128, 192), dtype=torch.float32)

prediction, metadata = predict_tiled(
    FakeDetector().eval(),
    image,
    device="cpu",
    tile_size=128,
    overlap=64,
)

assert metadata["tile_count"] == 2
assert metadata["candidates_before_merge"] == 2
assert len(prediction["boxes"]) == 1

torch.testing.assert_close(
    prediction["boxes"],
    torch.tensor([[80, 40, 100, 60]], dtype=torch.float32),
)

print("Coordinate translation and duplicate merging: PASS")

# ========== Empty-prediction test ===========
# Purpose: Ensure that an image with no returned detections doesn’t crash the tiling pipeline.

class EmptyDetector(torch.nn.Module):
    def forward(self, images):
        return [{
            "boxes": torch.empty((0, 4), dtype=torch.float32),
            "scores": torch.empty((0,), dtype=torch.float32),
            "labels": torch.empty((0,), dtype=torch.int64),
        }]


prediction, metadata = predict_tiled(
    EmptyDetector().eval(),
    image,
    device="cpu",
    tile_size=128,
    overlap=64,
)

assert prediction["boxes"].shape == (0, 4)
assert prediction["scores"].shape == (0,)
assert prediction["labels"].dtype == torch.int64
assert metadata["tile_count"] == 2

print("Empty predictions: PASS")
print("Tiled inference engine checkpoint: PASS")