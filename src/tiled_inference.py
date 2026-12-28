import torch
from torchvision.ops import batched_nms, clip_boxes_to_image

# Purpose: Cover the entire image without leaving an uncovered strip at the right or bottom edge.
def axis_starts(length, tile_size, overlap):
    """Return crop starting positions along one image dimension."""
    if length <= 0 or tile_size <= 0:
        raise ValueError("Image dimension and tile size must be positive.")

    if not 0 <= overlap < tile_size:
        raise ValueError("Overlap must be nonnegative and smaller than a tile.")

    if length <= tile_size:
        return [0]

    stride = tile_size - overlap
    starts = list(range(0, length - tile_size + 1, stride))

    # Anchor the final crop to the image boundary.
    final_start = length - tile_size
    if starts[-1] != final_start:
        starts.append(final_start)

    return starts

# =========== Predict and restore coordinates ============
# Purpose: Run each crop separately, then translate its detections back into full-image coordinates. Clipping keeps the resulting boxes inside the original image boundaries
@torch.inference_mode()
def predict_tiled(
    model,
    image,
    device="cuda",
    tile_size=1024,
    overlap=256,
    score_floor=0.01,
    merge_iou=0.50,
    max_detections=100,
):
    if model.training:
        raise ValueError("Call model.eval() before tiled inference.")

    if image.ndim != 3 or image.shape[0] != 3:
        raise ValueError("Expected an RGB tensor shaped (3, height, width).")

    if not image.is_floating_point():
        raise TypeError("Expected a floating-point image tensor.")

    if not 0 <= score_floor <= 1 or not 0 <= merge_iou <= 1:
        raise ValueError("Score floor and merge IoU must be between 0 and 1.")

    if not isinstance(max_detections, int) or max_detections <= 0:
        raise ValueError("max_detections must be a positive integer.")

    _, height, width = image.shape
    x_starts = axis_starts(width, tile_size, overlap)
    y_starts = axis_starts(height, tile_size, overlap)

    chunks = []

    for top in y_starts:
        for left in x_starts:
            crop = image[
                :,
                top:top + tile_size,
                left:left + tile_size,
            ]

            prediction = model([crop.to(device)])[0]

            boxes = prediction["boxes"].to(
                device="cpu", dtype=torch.float32
            )
            scores = prediction["scores"].to(
                device="cpu", dtype=torch.float32
            )
            labels = prediction["labels"].to(
                device="cpu", dtype=torch.int64
            )

            # Move crop-relative coordinates into the original image.
            offset = boxes.new_tensor([left, top, left, top])
            boxes = boxes + offset
            boxes = clip_boxes_to_image(boxes, (height, width))

            valid = (
                (scores >= score_floor)
                & torch.isfinite(scores)
                & torch.isfinite(boxes).all(dim=1)
                & (boxes[:, 2] > boxes[:, 0])
                & (boxes[:, 3] > boxes[:, 1])
            )

            if valid.any().item():
                chunks.append({
                    "boxes": boxes[valid],
                    "scores": scores[valid],
                    "labels": labels[valid],
                })
    
# Purpose: Suppress overlapping lower-scoring predictions while keeping different categories separate.
    if chunks:
        combined = {
            name: torch.cat([chunk[name] for chunk in chunks], dim=0)
            for name in ("boxes", "scores", "labels")
        }

        candidate_count = len(combined["boxes"])

        retained = batched_nms(
            combined["boxes"],
            combined["scores"],
            combined["labels"],
            merge_iou,
        )[:max_detections]

        result = {
            name: values[retained]
            for name, values in combined.items()
        }
    else:
        candidate_count = 0
        result = {
            "boxes": torch.empty((0, 4), dtype=torch.float32),
            "scores": torch.empty((0,), dtype=torch.float32),
            "labels": torch.empty((0,), dtype=torch.int64),
        }

    metadata = {
        "tile_size": tile_size,
        "overlap": overlap,
        "tile_count": len(x_starts) * len(y_starts),
        "score_floor": score_floor,
        "merge_iou": merge_iou,
        "max_detections": max_detections,
        "candidates_before_merge": candidate_count,
        "detections_returned": len(result["boxes"]),
    }

    return result, metadata

