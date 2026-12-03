"""Regenerate the one-column Task 3 figure from the registered target and measured bed heights."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.colors import LinearSegmentedColormap, Normalize
from PIL import Image, ImageOps

HERE = Path(__file__).parent
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman"], "pdf.fonttype": 42})
with np.load(HERE / "teaser_manip_heights.npz") as data:
    target = 1000 * (data["target_m"] - data["initial_m"])
    measured = 1000 * (data["final_m"] - data["initial_m"])
    regions = (data["trench_mask"], data["ridge_mask"])
    cells = data["cells_xy_m"]

# Keep one cell of context around the scored area and preserve the physical cell aspect ratio.
rows, cols = np.nonzero(regions[0] | regions[1])
crop = np.s_[rows.min() - 1 : rows.max() + 2, cols.min() - 1 : cols.max() + 2]
dx = float(cells[0, 1, 0] - cells[0, 0, 0])
dy = float(cells[1, 0, 1] - cells[0, 0, 1])
height, width = target[crop].shape
extent = (0, width * dx, 0, height * dy)

edges = []
for region in regions:
    mask = region[crop]
    horizontal = np.diff(np.pad(mask, ((1, 1), (0, 0))), axis=0)
    vertical = np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1)
    for row, col in np.argwhere(horizontal):
        edges.append(((col * dx, row * dy), ((col + 1) * dx, row * dy)))
    for row, col in np.argwhere(vertical):
        edges.append(((col * dx, row * dy), (col * dx, (row + 1) * dy)))

stops = [-16, -8, -4, -1.5, 0, 1.5, 4, 8, 16]
colors = ["#19327d", "#1866a8", "#2294a9", "#9ab5ad", "#e7c797", "#eac184", "#dd8646", "#bb4d2c", "#8f3329"]
palette = LinearSegmentedColormap.from_list("surface change", list(zip(np.interp(stops, [-16, 16], [0, 1]), colors)))
norm = Normalize(-16, 16, clip=True)

fig, axes = plt.subplots(1, 3, figsize=(3.48, 1.34), gridspec_kw={"width_ratios": [1.55, 1, 1]})
fig.subplots_adjust(left=0.007, right=0.993, top=0.84, bottom=0.23, wspace=0.08)
with Image.open(HERE / "teaser_manip_detail.jpg") as image:
    photo = ImageOps.fit(image, (1260, 720), centering=(0.5, 1.0))
axes[0].imshow(photo)
for ax, field in zip(axes[1:], (target, measured)):
    heatmap = ax.imshow(field[crop], origin="lower", extent=extent, cmap=palette, norm=norm, interpolation="nearest")
    ax.add_collection(LineCollection(edges, colors="#514c47", linewidths=0.5))
for ax, title in zip(axes, ("Settled sand", "Target change", "Measured change")):
    ax.set_title(title, fontsize=8, pad=2)
    ax.set(xticks=[], yticks=[])
    for spine in ax.spines.values():
        spine.set(color="#77716a", linewidth=0.45)

fig.text(0.22, 0.115, "Surface height change (mm)", size=7.3, ha="center", va="center")
color_ax = fig.add_axes([0.48, 0.10, 0.46, 0.047])
bar = fig.colorbar(heatmap, cax=color_ax, orientation="horizontal", ticks=[-16, 0, 16])
bar.ax.tick_params(labelsize=6.9, width=0.45, length=1.8, pad=1)
bar.outline.set_visible(False)
fig.savefig(HERE / "franka_stroke_score.pdf", dpi=400)
