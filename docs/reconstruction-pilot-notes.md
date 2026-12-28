# Initial reconstruction feasibility

## Configuration
- Model: DUSt3R ViTLarge BaseDecoder 224 linear
- Checkpoint revision: fd3c21d15d5653493b7d8ae71e268fa60532540c
- Input: two overlapping smartphone photographs
- Processed resolution: 224 x 224 per photograph
- Scene construction: PairViewer
- Latest paired-inference time: 1.903 seconds
- Peak PyTorch allocation during inference: 2068.8 MiB

## Findings
- Inference, scene construction, and colored PLY export succeeded.
- Second capture preserves substantially more identifiable shared content.
- Projections show recognizable dresser, basket, and floor-object regions.
- Surface curvature/spread remains visible.
- All scene points survived the current confidence mask.
- Confidence-filter behavior needs verification before formal experiments.

## Limits
- Scale is arbitrary.
- No dimensional accuracy has been measured.
- No iterative multi-view global optimization was performed.
- Runtime is a single-run observation, not a benchmark.