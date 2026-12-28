# Renovation Assistant

**Sparse-view reconstruction and visible drywall-damage detection**

I built Renovation Assistant for CSCI336: Topics in Computer Vision to investigate whether smartphone photographs could help document visible drywall damage and approximate indoor geometry.

The project combines a fine-tuned Faster R-CNN detector with a separate pretrained DUSt3R reconstruction pipeline. My focus is practical evaluation: what works with limited data and computing resources, what fails, and how to measure those limitations honestly.

> **Research prototype—not an inspection tool.** This project does not assess structural safety, diagnose concealed moisture, determine the cause of damage, or replace a professional inspection.

## Results and Current Status

### Detection

The detector recognizes one foreground class: `drywall_hole_or_chip`. It targets visible openings and localized breaks in painted drywall—not intact fasteners, general scuffs, filled repairs, or every kind of wall defect.

My local pilot contains:

- **8 positive photographs** with **11 annotated boxes**
- **5 target-free photographs**
- **9 training images**, **2 validation images**, and **2 reserved test images**
- Separate wall-section groups and fixed split seed **42**

The baseline uses COCO-pretrained Faster R-CNN with ResNet-50/FPN. I froze the ResNet body and trained the remaining components for ten epochs with batch size 1 and SGD at learning rate 0.005.

I compared full-image inference against 1024-pixel overlapping tiles using the same checkpoint.

| Validation measure | Full image | Tiled |
|---|---:|---:|
| True positives | 1 | 1 |
| False positives | 2 | 10 |
| False negatives | 0 | 0 |
| Precision | 0.3333 | 0.0909 |
| Recall | 1.0000 | 1.0000 |
| F1 | 0.5000 | 0.1667 |
| AP50 | 1.0000 | 0.1000 |
| False positives per negative image | 1.0 | 5.0 |

Fixed-threshold results use confidence **0.25** and matching IoU **0.50**. AP50 uses the saved ranked predictions, an internal score floor of **0.01**, and a maximum of **100 detections per image**.

**These results come from only two validation images and one annotated object. AP50 of 1.0 does not mean perfect practical performance.** The full-image model still produced false alarms, including a light switch.

Full-image inference took 0.040–0.045 seconds per validation image; tiled inference took 0.478–0.494 seconds. These are single warmed-up measurements, not a formal repeated benchmark.

The test set remains untouched. Full-image inference is the current prototype default—not a proven best method across other datasets.

### Reconstruction

Verified two-view DUSt3R inference produced colored point clouds with recognizable scene content, but surface distortion remains. Coordinates have arbitrary scale; I have not reported verified room dimensions.

An eight-view capture session and input-contact-sheet check are complete. Optimizer-based multi-view code has been prepared, but successful four/eight-view alignment and the controlled view-count comparison are not yet verified.

### Still unfinished

- Larger and more diverse training/evaluation datasets
- Metric scaling and held-out distance evaluation
- Completed two/four/eight-view reconstruction comparison
- Final test-set evaluation
- An integrated interface and 3D placement of detected defects

## Setup

### Tested environment

- VS Code with WSL2 Ubuntu 26.04
- Python 3.11
- NVIDIA GeForce RTX 5060 Ti, approximately 8 GB VRAM
- PyTorch 2.11.0+cu128
- Torchvision 0.26.0+cu128

The following commands target my CUDA-enabled Linux setup. Other hardware may need a different [PyTorch installation](https://pytorch.org/get-started/locally/).

Run commands from the repository root. Install [uv](https://docs.astral.sh/uv/getting-started/installation/) first.

### Detector environment

```bash
uv python install 3.11
uv venv --python 3.11 --seed .venv
source .venv/bin/activate

python -m pip install \
  "torch==2.11.0+cu128" \
  "torchvision==0.26.0+cu128" \
  --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements-detector.txt
```

### Reconstruction environment

The reconstruction scripts expect the upstream DUSt3R repository beside this repository:

```text
workspace/
├── renovation-assistant/
└── dust3r/
```

```bash
if [ ! -d ../dust3r ]; then
  git clone --recursive https://github.com/naver/dust3r.git ../dust3r
fi

git -C ../dust3r submodule update --init --recursive

deactivate
uv venv --python 3.11 --seed .venv-dust3r
source .venv-dust3r/bin/activate

python -m pip install \
  "torch==2.11.0+cu128" \
  "torchvision==0.26.0+cu128" \
  --index-url https://download.pytorch.org/whl/cu128

python -m pip install -r requirements-reconstruction.txt
```

Keep the environments separate. Record the upstream DUSt3R commit when reproducing an experiment:

```bash
git -C ../dust3r rev-parse HEAD
```

## Running the Project

### Data availability

Home photographs, processed images, reconstruction arrays, and trained checkpoints are excluded from Git.

**This is a code-and-results repository, not a downloadable end-to-end demo.** Reproducing my experiments requires the private assets. Using another dataset requires new annotations and manifests rather than reusing my sample assignments.

The detector expects:

```text
data/processed/pilot_one_class/
├── images/
└── annotations/

data/splits/
├── pilot_manifest.csv
├── pilot_train.csv
├── pilot_val.csv
└── pilot_test.csv
```

Processed annotations use pixel-coordinate `[x1, y1, x2, y2]` boxes and foreground label `1`. Negative images have empty box and label lists.

### Run synthetic tiling checks

This check does not require the private dataset or a trained checkpoint:

```bash
.venv/bin/python scripts/check_tiled_inference.py
```

It checks tile coverage, coordinate translation, duplicate merging, and empty predictions.

### Train the detector

After restoring or preparing the dataset and reviewed splits:

```bash
source .venv/bin/activate
python scripts/train_detector_baseline.py
```

The clean baseline checkpoint is:

```text
checkpoints/detector_pilot_clean10ep.pt
```

Training and inference scripts intentionally protect existing experiment outputs from overwriting.

### Compare inference methods

With the dataset and checkpoint available:

```bash
for mode in full tiled; do
  python scripts/compare_validation_inference.py --mode "$mode"
  python scripts/evaluate_validation_comparison.py --mode "$mode"
  python scripts/evaluate_validation_ap50.py --mode "$mode"
done
```

The runner saves predictions, annotated previews, configuration metadata, and resource measurements separately for each method.

Green rectangles show annotations; red rectangles show predictions.

### Run the verified reconstruction pilot

The original two-view script expects photographs at:

```text
data/raw/rooms/room_01/view_01.jpg
data/raw/rooms/room_01/view_02.jpg
```

```bash
.venv-dust3r/bin/python scripts/pilot_reconstruction.py
```

For the newer eight-view session, the input checker expects `view_01.jpg` through `view_08.jpg` under `data/raw/rooms/room_01_session_02/`:

```bash
.venv-dust3r/bin/python scripts/check_reconstruction_session.py
```

The multi-view optimizer extension remains experimental; its presence should not be interpreted as a verified result.

## Structure, Attribution, and Limitations

```text
src/           Dataset adapter and tiled-inference helper
scripts/       Preparation, checks, training, inference, and evaluation
configs/       Configuration and dependency constraints
docs/          Report and selected result snapshots
data/splits/   Reviewed split metadata
```

Project-specific scripts were developed and adapted with AI assistance. I collected the local data, ran the experiments, reviewed annotations and outputs, and corrected implementation problems. I did not implement the underlying detection or reconstruction architectures from scratch.

### Research and software credits

- [Faster R-CNN — Ren et al.](https://arxiv.org/abs/1506.01497)
- [Torchvision detection tutorial](https://docs.pytorch.org/tutorials/intermediate/torchvision_tutorial.html)
- [DUSt3R — official implementation](https://github.com/naver/dust3r)
- [DUSt3R pretrained checkpoint](https://huggingface.co/naver/DUSt3R_ViTLarge_BaseDecoder_224_linear)
- [Microsoft COCO](https://arxiv.org/abs/1405.0312) and [COCO evaluation API](https://github.com/cocodataset/cocoapi)
- [Labelme](https://github.com/wkentaro/labelme)
- [NumPy](https://numpy.org/), [Pillow](https://pillow.readthedocs.io/), [Matplotlib](https://matplotlib.org/), [Trimesh](https://trimesh.org/), and [OpenCV](https://opencv.org/)

Review the [DUSt3R license](https://github.com/naver/dust3r/blob/main/LICENSE), upstream notices, and checkpoint terms before redistributing components or considering commercial use. This repository does not grant additional rights to third-party code or weights.

The main limitations are the tiny single-house dataset, fixture-related false positives, weakly textured reconstruction inputs, and lack of verified metric geometry. Future work should prioritize stronger independent data and controlled evaluation—not simply more training epochs or more convincing-looking visualizations.