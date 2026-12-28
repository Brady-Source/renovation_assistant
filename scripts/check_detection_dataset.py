import sys
from pathlib import Path

from torch.utils.data import DataLoader

# ======== Test every sample ==========
# Purpose: Read all eight samples, then confirm that batching works.
PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from src.defect_dataset import DefectDataset, collate_detection_batch

dataset = DefectDataset(
    PROJECT / "data/processed/pilot_one_class"
)

print("Dataset images:", len(dataset))

total_boxes = 0

for index in range(len(dataset)):
    image, target = dataset[index]
    count = len(target["boxes"])
    total_boxes += count

    print(
        f"Sample {index}: "
        f"image={tuple(image.shape)}, "
        f"boxes={tuple(target['boxes'].shape)}, "
        f"labels={target['labels'].tolist()}"
    )

print("Total boxes:", total_boxes)

loader = DataLoader(
    dataset,
    batch_size=2,
    shuffle=False,
    num_workers=0,
    collate_fn=collate_detection_batch,
)

images, targets = next(iter(loader))

print("Batch image count:", len(images))
print("Batch target count:", len(targets))
print("Detection dataset checkpoint: PASS")