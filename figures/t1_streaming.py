"""Streaming MPM figure (two columns wide).

Left half, full MPM against streaming MPM (with the tile cache), sleeping off: memory and step time against the
terrain length (a, b) and per environment against the number of environments (c, d) for the dragged box, read from
the benchmark logs, and for the tabletop soil manipulation (e, f), from the two numbers that the paper text reports.
Right half, humanoid runs: force of the sand on both feet against the phase of one path, with the start of the
second pass enlarged beside it (g), and the height error of the terrain surface at the end of the run (streaming
minus full MPM) seen from above for every path (h).
Read-only on the logs.

    python figures/t1_streaming.py <IsaacLab checkout> <humanoid runs> [path for the force panels] [seeds]

Writes figures/t1_streaming_g1.pdf.
"""

import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.lines
import matplotlib.patches
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(sys.argv[1]).expanduser()
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks" / "t1"))
import paper_figures as cost  # noqa: E402

import site_slides as slides  # noqa: E402

COST_LOGS = str(ROOT / "logs" / "t1" / "rtx5090")
G1_NAMES = (("circle", "Circle"), ("spiral", "Spiral"), ("s_shape", "S-shape"), ("lemniscate", "Lemniscate"))
"""Order of the maps: the two compact paths first, then the two long ones, so that neighbouring maps have a like shape."""
SEEDS = (42, 43, 44)
G1_RUNS = Path(sys.argv[2]).expanduser()
FORCE_PATH = sys.argv[3] if len(sys.argv) > 3 else "lemniscate"
if len(sys.argv) > 4:
    SEEDS = tuple(int(seed) for seed in sys.argv[4].split(","))
TRAJECTORIES = tuple((title, str(G1_RUNS / name), name) for name, title in G1_NAMES)
OUT = Path(__file__).with_name("t1_streaming_g1.pdf")
ZOOM = (0.4, 0.6)
"""Phase window of the closer view: the end of the first pass and the start of the second."""
TABLETOP = {"full": (10.46 * 1024.0, 1000.0 / 6.8), "stream_cache": (3.24 * 1024.0, 1000.0 / 39.3)}
"""Tabletop arm on one L40, one run per mode: peak GPU memory [MiB] and time per control step [ms], from the peak
memory in GiB and the control steps per second given in the paper text."""

SUBSTEPS, CELL = 4, 0.04
BAND = 0.30  # half-width of the band around the path in which the height error is shown [m]
PHASE_BINS = 200  # bins over the two passes for the humanoid runs
WIDTH = 7.16  # text width of the paper [in]
REFERENCE_FILL, REFERENCE_EDGE, REFERENCE_LINE = "#DCE3EC", "#5A6472", "#4A5A70"
"""Full MPM: a slate line on a light fill of the same hue; the legend shows the two together."""
STREAM = cost.COLOR["stream_cache"]
GAIN = "#1B52A8"
"""Colour of the ratio written into a cost panel: the blue of the ratios in the robot-task figure."""
MODE_COLOR = {"full": REFERENCE_LINE, "stream_cache": STREAM}
MODE_MARKER = {"full": "o", "stream_cache": "s"}

plt.rcParams.update(cost.FONT)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman"],  # Times-like, as the body of the paper
        "mathtext.fontset": "stix",
        "font.size": 7,
        "axes.linewidth": 0.5,
        "xtick.major.width": 0.5,
        "ytick.major.width": 0.5,
        "xtick.major.size": 2,
        "ytick.major.size": 2,
    }
)


# ----------------------------------------------------------------------------- data of one run
def smooth(values, window=50):
    """Moving average over one second; at the two ends it averages the samples that exist, not zeros."""
    kernel = np.ones(window)
    return np.convolve(values, kernel, mode="same") / np.convolve(np.ones(len(values)), kernel, mode="same")


def terminal_map(height, level, lower, path):
    """Height change of the terrain at the end of the run [cm] inside a band around the path, seen from above.

    ``level`` is the reference height [m]; None takes the median of the terrain farther than 0.5 m from the path and
    from the walls of the bed in the same map (a streamed bed has no map of the whole terrain at the start, and the
    strips at the walls of a full bed lie lower than the rest). Returns the map (NaN outside the band) and its extent (x0, x1, y0, y1) relative to the
    centre of the path [m].
    """
    grid = height.copy()
    x = lower[0] + (np.arange(grid.shape[0]) + 0.5) * CELL
    y = lower[1] + (np.arange(grid.shape[1]) + 0.5) * CELL
    cells = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
    distance = np.linalg.norm(cells[:, None, :] - path[None, :, :], axis=2).min(axis=1).reshape(grid.shape)
    if level is None:
        gx, gy = np.meshgrid(x, y, indexing="ij")
        inner = (gx > x[0] + 0.5) & (gx < x[-1] - 0.5) & (gy > y[0] + 0.5) & (gy < y[-1] - 0.5)  # not the strips at the walls
        level = np.nanmedian(grid[(distance > 0.5) & inner & np.isfinite(grid)])
    grid[~np.isfinite(grid)] = level
    grid = 100.0 * (grid - level)
    grid[distance > BAND] = np.nan
    centre = 0.5 * (path.min(axis=0) + path.max(axis=0))
    extent = (lower[0] - centre[0], lower[0] + grid.shape[0] * CELL - centre[0], lower[1] - centre[1], lower[1] + grid.shape[1] * CELL - centre[1])
    return grid, extent


def load_g1(directory, mode, seed):
    """One humanoid run: magnitude of the force of the sand on the feet against phase, and the terrain change at the end."""
    name = f"{mode}_s{seed}"
    meta = json.load(open(os.path.join(directory, name + ".json")))
    assert meta["status"] == "ok" and meta["completed"], name
    steps = np.load(os.path.join(directory, name + "_steps.npz"))["steps"]
    data = np.load(os.path.join(directory, name + ".npz"))
    column = {label: k for k, label in enumerate(meta["step_columns"])}
    # magnitude of each component on each foot, summed over the two feet. The signed sum would average to the weight
    # of the robot and to its small acceleration over a step cycle (a few newtons sideways), because braking and
    # push-off cancel; the magnitudes keep the size of the forces between foot and sand.
    force = sum(np.abs(steps[:, [column[f"{side}_force_{axis}"] for axis in "xyz"]]) for side in ("left", "right"))
    force = np.stack([smooth(force[:, k], window=200) for k in range(3)], axis=1)  # one second of physics steps
    walking = steps[:, column["turning"]] < 0.5
    index = np.clip((steps[:, column["phase"]] / 2.0 * PHASE_BINS).astype(int), 0, PHASE_BINS - 1)
    binned = np.full((PHASE_BINS, 3), np.nan)
    for k in np.unique(index[walking]):
        binned[k] = force[walking & (index == k)].mean(axis=0)
    final, extent = terminal_map(data["height_terrain_end"], None, data["terrain_lower"], data["path"] + data["env_origin"][:2])
    return {"force": binned, "final": final, "extent": extent}


def mean_runs(directory, mode):
    runs = [load_g1(directory, mode, seed) for seed in SEEDS]
    return {
        "force": np.nanmean([r["force"] for r in runs], axis=0),
        "phase": (np.arange(PHASE_BINS) + 0.5) / PHASE_BINS,  # 0 at the start, 1 at the end of the second pass
        "final": np.mean([r["final"] for r in runs], axis=0),
        "extent": runs[0]["extent"],
    }


# ----------------------------------------------------------------------------- figure
fig = plt.figure(figsize=(WIDTH, 2.6))
outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.12], left=0.066, right=0.94, top=0.905, bottom=0.125, wspace=0.17)


def gain(ratio, memory):
    """Label of a panel: how many times less memory, or how many times faster, streaming MPM is than full MPM."""
    number = f"{ratio:.0f}" if ratio >= 9.95 else f"{ratio:.1f}"
    return f"$\\times$1/{number} memory" if memory else f"$\\times${number} speed-up"


def style(axis):
    axis.grid(True, which="major", linestyle="--", linewidth=0.3, alpha=0.45)
    axis.tick_params(length=2, pad=1.5)
    axis.xaxis.labelpad = 1.0
    axis.yaxis.labelpad = 1.5


def thousands(value, _):
    return f"{value / 1000:g}k" if value >= 1000 else f"{value:g}"


# left half: cost of full MPM and of streaming MPM
left = outer[0].subgridspec(3, 2, height_ratios=[1.0, 1.0, 0.72], wspace=0.50, hspace=1.0)
cost_axes = np.array([[fig.add_subplot(left[i, j]) for j in range(2)] for i in range(3)])
sweeps = (
    ("terrain", "x", slides.LENGTHS, "terrain length [m]", ("vram", "step")),
    ("envs", "n", slides.ENV_COUNTS, "number of environments", ("vram_env", "step_env")),
)
ylabels = (("Memory\nusage [MiB]", "Step time\n[ms]"), ("Memory usage\nper env [MiB]", "Step time\nper env [ms]"))
letters = iter("abcdef")
for row, (prefix, key, values, xlabel, columns) in enumerate(sweeps):
    rows = slides.cost_rows(slides.collect(COST_LOGS, prefix, key, values))
    for col, name in enumerate(columns):
        axis = cost_axes[row, col]
        shown = []
        for mode in ("full", "stream_cache"):
            points = [(r["x"], r[name]) for r in rows if r["terrain"] == mode and r["sleep"] == "off" and r["status"] == "ok"]
            xs, ys = zip(*points)
            shown += list(xs)
            axis.plot(xs, ys, marker=MODE_MARKER[mode], color=MODE_COLOR[mode], markersize=2.6, markeredgewidth=0.5, linewidth=0.9)
            print(f"{prefix:8s} {name:9s} {mode:13s}: x = {xs[0]:g} to {xs[-1]:g}, first {ys[0]:9.1f}, last {ys[-1]:9.1f}")
        ticks = sorted(set(shown))
        axis.set_xscale("log", base=2)
        axis.set_xticks(ticks)
        axis.set_xticklabels([f"{v:g}" if i % 2 == 0 else "" for i, v in enumerate(ticks)])
        axis.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        axis.set_yscale("log")
        axis.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1.0, 3.0)))
        axis.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(thousands))
        axis.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        axis.set_ylabel(ylabels[row][col])
        axis.set_xlabel(f"({next(letters)}) {xlabel}")
        style(axis)
        # streaming MPM against full MPM at the largest value that full MPM reaches: a bracket there and the ratio
        last = max(r["x"] for r in rows if r["terrain"] == "full" and r["sleep"] == "off" and r["status"] == "ok")
        high, low = (
            next(r[name] for r in rows if r["terrain"] == mode and r["sleep"] == "off" and r["status"] == "ok" and r["x"] == last)
            for mode in ("full", "stream_cache")
        )
        axis.annotate(
            "", xy=(last * 1.22, low), xytext=(last * 1.22, high),
            arrowprops=dict(arrowstyle="|-|,widthA=0.28,widthB=0.28", color=REFERENCE_EDGE, linewidth=0.6, mutation_scale=5, shrinkA=0, shrinkB=0),
        )  # fmt: skip
        if row == 0:
            axis.set_xlim(right=last * 1.45)
        corner = (0.04, "left") if row == 0 else (0.97, "right")  # the corner that the curves leave free
        axis.text(corner[0], 0.96, gain(high / low, col == 0), transform=axis.transAxes, ha=corner[1], va="top", fontsize=6, color=GAIN, fontweight="bold")
        print(f"{prefix:8s} {name:9s} at x = {last:g}: full {high:.1f}, streaming {low:.1f}, ratio {high / low:.2f}")
# tabletop soil manipulation: one run per mode, so two bars per quantity
for col, label in enumerate(("Memory\nusage [MiB]", "Step time\n[ms]")):
    axis = cost_axes[2, col]
    heights = [TABLETOP[mode][col] for mode in ("full", "stream_cache")]
    axis.bar([0, 1], heights, width=0.62, color=[MODE_COLOR["full"], MODE_COLOR["stream_cache"]], zorder=2)
    for x, height in zip((0, 1), heights):
        axis.text(x, height, thousands(round(height, -2), None) if col == 0 else f"{height:.0f}", ha="center", va="bottom", fontsize=5.5)
    axis.set_xlim(-0.75, 1.75)
    axis.set_ylim(0.0, 1.32 * max(heights))
    axis.set_xticks([])
    axis.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
    axis.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(thousands))
    axis.set_ylabel(label)
    axis.set_xlabel(f"({next(letters)}) soil manipulation")
    style(axis)
    axis.text(0.97, 0.96, gain(heights[0] / heights[1], col == 0), transform=axis.transAxes, ha="right", va="top", fontsize=6, color=GAIN, fontweight="bold")
    print(f"soil manipulation, {'memory' if col == 0 else 'step time'}: full {heights[0]:.1f}, streaming {heights[1]:.1f}, ratio {heights[0] / heights[1]:.2f}")
    axis.grid(False, axis="x")
fig.align_ylabels(cost_axes[:, 0])
fig.align_ylabels(cost_axes[:, 1])

# right half: forces on the feet along one path, the whole run on the left and an enlarged window on the right, and
# the terrain at the end of every path
right = outer[1].subgridspec(2, 1, height_ratios=[3.0, 2.0], hspace=0.50)
runs = {name: (mean_runs(directory, "full"), mean_runs(directory, "stream_cache")) for _, directory, name in TRAJECTORIES}
full, stream = runs[FORCE_PATH]
title = dict((name, title) for title, _, name in TRAJECTORIES)[FORCE_PATH]
forces = right[0].subgridspec(3, 2, width_ratios=[1.35, 1.0], hspace=0.28, wspace=0.20)
force_axes = np.array([[fig.add_subplot(forces[k, j]) for j in range(2)] for k in range(3)])  # [component, whole / enlarged]
for k, name in enumerate("xyz"):
    valid = np.isfinite(stream["force"][:, k]) & np.isfinite(full["force"][:, k])
    error = np.sqrt(np.mean((stream["force"][valid, k] - full["force"][valid, k]) ** 2))
    print(f"{title}: F{name} rms difference {error:6.1f} N, rms of full MPM {np.sqrt(np.mean(full['force'][valid, k] ** 2)):6.1f} N")
    settled = full["phase"] > 0.015  # the first moments hold the transient of the start
    both = np.concatenate([full["force"][settled, k], stream["force"][settled, k]])
    both = both[np.isfinite(both)]
    bottom, top = min(both.min(), 0.0), max(both.max(), 0.0)
    for j, (low, high) in enumerate(((0.0, 1.0), ZOOM)):
        axis = force_axes[k, j]
        # filled area without an outline and the curve on top: where a phase bin is empty (in-place turn) the curve breaks
        axis.fill_between(full["phase"], 0.0, full["force"][:, k], facecolor=REFERENCE_FILL, edgecolor="none", linewidth=0, zorder=1)
        # streaming as the wider line below, full MPM as a thin dark line on top, so that both stay visible
        axis.plot(stream["phase"], stream["force"][:, k], color=STREAM, linewidth=1.3, zorder=2)
        axis.plot(full["phase"], full["force"][:, k], color=REFERENCE_LINE, linewidth=0.55, zorder=3)
        axis.axhline(0.0, color=REFERENCE_EDGE, linewidth=0.4)
        axis.axvline(0.5, color=REFERENCE_EDGE, linewidth=0.4, linestyle=(0, (2, 2)))  # start of the second pass
        if j == 0 or k < 2:  # the enlarged window keeps the force scale of the whole run
            axis.set_ylim(bottom - 0.14 * (top - bottom), top + 0.14 * (top - bottom))
        else:  # the vertical force is nearly constant: a band around the weight of the robot
            centre = np.nanmean(full["force"][(full["phase"] > low) & (full["phase"] < high), k])
            axis.set_ylim(centre - 30.0, centre + 30.0)
        axis.set_xlim(low, high)
        axis.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0] if j == 0 else [0.4, 0.45, 0.5, 0.55, 0.6])
        axis.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        axis.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
        axis.tick_params(length=2, pad=1.5)
        axis.xaxis.labelpad = 1.0
        axis.yaxis.labelpad = 1.5
        axis.spines[["top", "right"]].set_visible(False)
        if k < 2:
            axis.set_xticklabels([])
        if j == 0:
            axis.set_ylabel(f"$|F_{name}|$ [N]")
            axis.axvspan(*ZOOM, facecolor="#F3E3B5", edgecolor="none", alpha=0.55, zorder=0)  # the enlarged window
fig.align_ylabels(force_axes[:, 0])
# the enlarged window: a dotted border around it in the whole run, and an arrow from it to the top of the panels on
# the right, which show it enlarged
fig.canvas.draw()
to_figure = fig.transFigure.inverted()
x0, x1 = (to_figure.transform(force_axes[0, 0].transData.transform((edge, 0.0)))[0] for edge in ZOOM)
upper, lower, target = force_axes[0, 0].get_position(), force_axes[2, 0].get_position(), force_axes[0, 1].get_position()
fig.add_artist(
    matplotlib.patches.Rectangle(
        (x0, lower.y0), x1 - x0, upper.y1 - lower.y0, transform=fig.transFigure, fill=False,
        edgecolor=REFERENCE_EDGE, linewidth=0.8, linestyle=(0, (1, 1.5)), zorder=6,
    )
)  # fmt: skip
fig.add_artist(
    matplotlib.patches.FancyArrowPatch(
        (x1, upper.y1), (0.5 * (target.x0 + target.x1), target.y1 + 0.006), transform=fig.transFigure,
        connectionstyle="arc3,rad=-0.22", arrowstyle="-|>", mutation_scale=6, color=REFERENCE_EDGE, linewidth=0.7, zorder=6,
    )
)  # fmt: skip
fig.canvas.draw()
first, last = force_axes[2, 0].get_position(), force_axes[2, 1].get_position()
fig.text(0.5 * (first.x0 + last.x1), first.y0 - 0.085, f"(g) Phase, {title.lower()}", ha="center", va="center", fontsize=7)

maps = right[1].subgridspec(1, len(TRAJECTORIES), wspace=0.10)
map_axes = []
for column, (name_title, _, name) in enumerate(TRAJECTORIES):
    full_run, stream_run = runs[name]
    map_axis = fig.add_subplot(maps[0, column])
    difference = stream_run["final"] - full_run["final"]
    inside = np.isfinite(difference)
    print(f"{name_title}: height error at the end, rms {np.sqrt(np.mean(difference[inside] ** 2)):.2f} cm, largest {np.abs(difference[inside]).max():.2f} cm")
    x0, x1, y0, y1 = full_run["extent"]
    image = map_axis.imshow(difference.T, extent=(x0, x1, y0, y1), origin="lower", cmap="RdBu_r", vmin=-8.0, vmax=8.0, interpolation="nearest")
    map_axis.contour(
        np.linspace(x0, x1, difference.shape[0]), np.linspace(y0, y1, difference.shape[1]), inside.T.astype(float), levels=[0.5], colors="#9A9A9A", linewidths=0.4
    )
    xs, ys = np.nonzero(inside.any(axis=1))[0], np.nonzero(inside.any(axis=0))[0]
    map_axis.set_xlim(x0 + (xs[0] - 2) * CELL, x0 + (xs[-1] + 3) * CELL)
    map_axis.set_ylim(y0 + (ys[0] - 2) * CELL, y0 + (ys[-1] + 3) * CELL)
    map_axis.set_aspect("equal", anchor="C")
    map_axis.set_title(name_title, fontsize=6, pad=1.5)
    map_axis.set_xlabel("x [m]")
    if column == 0:
        map_axis.set_ylabel("y [m]")
    map_axis.tick_params(length=2, pad=1.0, labelsize=5)
    map_axis.locator_params(nbins=3)
    place = map_axis.get_position()  # leave room for the tick labels of the neighbouring map
    map_axis.set_position([place.x0 + 0.012, place.y0, place.width - 0.012, place.height])
    map_axis.xaxis.labelpad = 1.0
    map_axes.append(map_axis)
fig.canvas.draw()
first, last = map_axes[0].get_position(), map_axes[-1].get_position()
fig.text(0.5 * (first.x0 + last.x1), 0.015, "(h) Surface height error at the end of the run", ha="center", va="bottom", fontsize=7)
bar_axis = fig.add_axes([last.x1 + 0.005, last.y0, 0.006, last.height])
bar = fig.colorbar(image, cax=bar_axis, ticks=[-8, 0, 8])
bar.ax.tick_params(labelsize=5, length=1.5, pad=1.0)
bar.set_label("height error [cm]", fontsize=5.5, labelpad=1.5)

# one legend for both halves
fig.legend(
    [
        (matplotlib.patches.Patch(facecolor=REFERENCE_FILL, edgecolor="none"), matplotlib.lines.Line2D([], [], color=REFERENCE_LINE, linewidth=0.9, marker="o", markersize=2.6)),
        matplotlib.lines.Line2D([], [], color=STREAM, linewidth=1.3, marker="s", markersize=2.6),
    ],
    ["Full MPM", "Streaming MPM"],
    loc="lower center",
    bbox_to_anchor=(0.5, 0.94),
    ncol=2,
    frameon=False,
    fontsize=7,
    handlelength=1.9,
    columnspacing=1.6,
    handletextpad=0.4,
    borderaxespad=0.0,
)
fig.savefig(OUT)
print("wrote", OUT)
if len(sys.argv) > 5:  # preview image
    fig.savefig(sys.argv[5], dpi=260)
