# Pretrained detector feasibility

- GPU: NVIDIA GeForce RTX 5060 Ti, approximately 8 GB VRAM
- PyTorch: 2.11.0+cu128
- Torchvision: 0.26.0+cu128
- Pilot input: 1152 x 864 pixels before internal model resizing
- Model resize settings: min_size=640, max_size=960
- Warm-up passes: 3
- Timed passes: 5
- Median warmed-up forward pass: approximately 0.032 seconds
- Additional-pass peak PyTorch allocation: 437.8 MiB
- Display threshold: 0.50
- Displayed predictions: 15

## Interpretation

Pretrained detector inference and visualization work on this hardware.
This is not a drywall-defect accuracy evaluation.
Timings exclude image loading, preprocessing, drawing, and saving.
Some predictions require manual review.