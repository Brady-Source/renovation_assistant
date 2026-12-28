import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import trimesh

parser = argparse.ArgumentParser()
parser.add_argument("--cloud", type=Path, required=True)
args = parser.parse_args()

if not args.cloud.is_file():
    raise SystemExit(f"Point cloud not found: {args.cloud}")

cloud = trimesh.load(str(args.cloud), process=False)

if not isinstance(cloud, trimesh.points.PointCloud):
    raise SystemExit("Expected a PLY point cloud, not a mesh or scene.")

points = np.asarray(cloud.vertices)
colors = np.asarray(cloud.colors)[:, :3] / 255.0

valid = np.isfinite(points).all(axis=1)
points = points[valid]
colors = colors[valid]

if len(points) == 0:
    raise SystemExit("The cloud contains no finite points.")

print("Loaded finite points:", len(points))

# Use a reproducible random sample for display only.
rng = np.random.default_rng(42)
indices = rng.choice(
    len(points),
    size=min(25000, len(points)),
    replace=False,
)

sample = points[indices]
sample_colors = colors[indices]

# Each panel discards one coordinate, revealing a different cross-view.
planes = [
    (0, 1, "X", "Y", "XY projection"),
    (0, 2, "X", "Z", "XZ projection"),
    (2, 1, "Z", "Y", "ZY projection"),
]

figure, panels = plt.subplots(1, 3, figsize=(15, 6))

for panel, (horizontal, vertical, xlabel, ylabel, title) in zip(
    panels, planes
):
    panel.scatter(
        sample[:, horizontal],
        sample[:, vertical],
        c=sample_colors,
        s=1,
        linewidths=0,
    )
    panel.set_aspect("equal", adjustable="box")
    panel.set_xlabel(xlabel)
    panel.set_ylabel(ylabel)
    panel.set_title(title)
    panel.grid(alpha=0.25)

    # Display Y downward in panels containing it; geometry is unchanged.
    if vertical == 1:
        panel.yaxis.set_inverted(True)

figure.suptitle("Point-cloud diagnostics — arbitrary scale")
figure.tight_layout()

destination = args.cloud.with_name(
    args.cloud.stem + "_projections.png"
)
figure.savefig(destination, dpi=160)
plt.close(figure)

print("Saved:", destination.resolve())