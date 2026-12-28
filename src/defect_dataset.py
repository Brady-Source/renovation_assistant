import json
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms.functional import to_tensor

# ========= Create the dataset adapter ============
# Purpose: Give PyTorch a way to count and locate the annotated samples.
class DefectDataset(Dataset):
    def __init__(self, root):
        self.root = Path(root)
        self.annotations = sorted(
            (self.root / "annotations").glob("*.json")
        )

        if not self.annotations:
            raise ValueError(f"No annotation files found under {self.root}")

    def __len__(self):
        return len(self.annotations)
    def __getitem__(self, index):
        annotation_path = self.annotations[index]
        record = json.loads(
            annotation_path.read_text(encoding="utf-8")
        )

        image_path = self.root / record["image"]

        with Image.open(image_path) as original:
            if original.size != (record["width"], record["height"]):
                raise ValueError(f"Image-size mismatch: {image_path}")

            # Convert RGB pixels to float32 with values from 0 to 1.
            image = to_tensor(original.convert("RGB"))

        # Reshaping also supports future negative images with no boxes.
        boxes = torch.tensor(
            record["boxes"], dtype=torch.float32
        ).reshape(-1, 4)

        labels = torch.tensor(
            record["labels"], dtype=torch.int64
        )

        if labels.shape != (len(boxes),):
            raise ValueError(f"Box/label mismatch: {annotation_path}")

        if not torch.isfinite(boxes).all():
            raise ValueError(f"Non-finite box: {annotation_path}")

        width, height = record["width"], record["height"]

        if len(boxes):
            valid = (
                (boxes[:, 0] >= 0)
                & (boxes[:, 1] >= 0)
                & (boxes[:, 2] <= width)
                & (boxes[:, 3] <= height)
                & (boxes[:, 2] > boxes[:, 0])
                & (boxes[:, 3] > boxes[:, 1])
            )
            if not valid.all():
                raise ValueError(f"Invalid box: {annotation_path}")

        if not (labels == 1).all():
            raise ValueError(f"Unexpected class ID: {annotation_path}")

        area = (
            (boxes[:, 2] - boxes[:, 0])
            * (boxes[:, 3] - boxes[:, 1])
        )

        target = {
            "boxes": boxes,
            "labels": labels,
            "image_id": torch.tensor(index, dtype=torch.int64),
            "area": area,
            "iscrowd": torch.zeros(len(boxes), dtype=torch.int64),
        }

        return image, target

# ========= Handle variable-sized batches ==========
# Purpose: Keep images and targets as lists rather than forcing everything into one stacked tensor.
def collate_detection_batch(batch):
    images, targets = zip(*batch)
    return list(images), list(targets)