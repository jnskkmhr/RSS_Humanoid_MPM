"""Streaming MPM figure (two columns wide).

Left half: cost against terrain length (top) and cost per environment against the number of environments (bottom),
drawn by the benchmark's own figure script (scripts/benchmarks/t1/paper_figures.py).
Right half: one column per trajectory of a box dragged for two laps along a closed path. Rows: the three components
of the force of the sand on the box in full MPM (filled) and in streaming MPM with the tile cache (line), and against
the phase of the trajectory, and below them the height error of the terrain at the end of the run (streaming minus
full MPM) seen from above.
Read-only on the logs.

    python figures/t1_streaming.py <IsaacLab checkout with the benchmark scripts and logs>
    python figures/t1_streaming.py <IsaacLab checkout> <humanoid runs> [trajectories, comma separated] [seeds]

Writes figures/t1_streaming.pdf.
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

COST_LOGS = str(ROOT / "logs" / "t1" / "rtx5090")
G1_NAMES = (("circle", "Circle"), ("spiral", "Spiral"), ("s_shape", "S-shape"), ("lemniscate", "Lemniscate"))
"""Order of the columns: the two compact paths first, then the two long ones, so that neighbouring maps have a like shape."""
SEEDS = (42, 43, 44)
if len(sys.argv) > 2:  # humanoid runs: one directory per trajectory below the given one
    G1_RUNS = Path(sys.argv[2]).expanduser()
    wanted = sys.argv[3].split(",") if len(sys.argv) > 3 else [name for name, _ in G1_NAMES]
    if len(sys.argv) > 4:
        SEEDS = tuple(int(seed) for seed in sys.argv[4].split(","))
    TRAJECTORIES = tuple(
        (title, str(G1_RUNS / name), "g1")
        for name, title in G1_NAMES
        if name in wanted
        and all((G1_RUNS / name / f"{mode}_s{seed}_steps.npz").exists() for mode in ("full", "stream_cache") for seed in SEEDS)
    )
    OUT = Path(__file__).with_name("t1_streaming_g1.pdf")
else:  # rigid box on the lemniscate
    TRAJECTORIES = (("Lemniscate", str(ROOT / "logs" / "t1" / "force_fig_20261130"), "box"),)
    OUT = Path(__file__).with_suffix(".pdf")
"""Title, directory and kind of the runs of each trajectory; a directory holds <mode>_s<seed>.json/.npz/_steps.npz."""

SUBSTEPS, CELL = 4, 0.04
BAND = 0.30  # half-width of the band around the path in which the height error is shown [m]
PHASE_BINS = 200  # bins over the two passes for the humanoid runs
WIDTH = 7.16  # text width of the paper [in]
REFERENCE_FILL, REFERENCE_EDGE, REFERENCE_LINE = "#DCE3EC", "#5A6472", "#4A5A70"
"""Full MPM: a slate line on a light fill of the same hue; the legend shows the two together."""
STREAM = cost.COLOR["stream_cache"]

plt.rcParams.update(cost.FONT)
plt.rcParams.update(
    {
        "font.family": "DejaVu Serif",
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
    """Moving average over one second of control steps."""
    return np.convolve(values, np.ones(window) / window, mode="same")


def terminal_map(height, level, lower, path):
    """Height change of the terrain at the end of the run [cm] inside a band around the path, seen from above.

    ``level`` is the reference height [m]; None takes the median of the terrain farther than 0.5 m from the path in
    the same map, as the benchmark's analysis of the humanoid runs does (a streamed bed has no map of the whole
    terrain at the start). Returns the map (NaN outside the band) and its extent (x0, x1, y0, y1) relative to the
    centre of the path [m].
    """
    grid = height.copy()
    x = lower[0] + (np.arange(grid.shape[0]) + 0.5) * CELL
    y = lower[1] + (np.arange(grid.shape[1]) + 0.5) * CELL
    cells = np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)
    distance = np.linalg.norm(cells[:, None, :] - path[None, :, :], axis=2).min(axis=1).reshape(grid.shape)
    if level is None:
        level = np.nanmedian(grid[(distance > 0.5) & np.isfinite(grid)])
    grid[~np.isfinite(grid)] = level
    grid = 100.0 * (grid - level)
    grid[distance > BAND] = np.nan
    centre = 0.5 * (path.min(axis=0) + path.max(axis=0))
    extent = (lower[0] - centre[0], lower[0] + grid.shape[0] * CELL - centre[0], lower[1] - centre[1], lower[1] + grid.shape[1] * CELL - centre[1])
    return grid, extent


def load(directory, mode, seed):
    name = f"{mode}_s{seed}"
    meta = json.load(open(os.path.join(directory, name + ".json")))
    assert meta["status"] == "ok", name
    steps = np.load(os.path.join(directory, name + "_steps.npz"))["steps"]
    probe = np.load(os.path.join(directory, name + ".npz"))
    marks = meta["phase_end_steps"]
    assert len(steps) == SUBSTEPS * meta["steps_run"], name
    start, lap_1, lap_2 = marks["settle_in"], marks["lap_1"], marks["lap_2"]
    # force of the sand on the box in the world frame, mean over the physics steps of each control step
    force = steps[:, 6:9].reshape(-1, SUBSTEPS, 3).mean(axis=1)
    force = np.stack([smooth(force[:, k]) for k in range(3)], axis=1)[start:lap_2]
    target = steps[:, 9:11].reshape(-1, SUBSTEPS, 2)[:, 0] + probe["env_origin"][:2]
    level = meta["surface_z_after_presettle_m"]
    final, extent = terminal_map(probe["height_terrain_lap_2"], level, probe["terrain_lower"], target[start:lap_1:4])
    return {"force": force, "lap_steps": lap_1 - start, "final": final, "extent": extent}


def load_g1(directory, mode, seed):
    """One humanoid run: force of the sand on both feet together against phase, and the terrain change at the end."""
    name = f"{mode}_s{seed}"
    meta = json.load(open(os.path.join(directory, name + ".json")))
    assert meta["status"] == "ok" and meta["completed"], name
    steps = np.load(os.path.join(directory, name + "_steps.npz"))["steps"]
    data = np.load(os.path.join(directory, name + ".npz"))
    column = {label: k for k, label in enumerate(meta["step_columns"])}
    force = sum(steps[:, [column[f"{side}_force_{axis}"] for axis in "xyz"]] for side in ("left", "right"))
    force = np.stack([smooth(force[:, k], window=200) for k in range(3)], axis=1)  # one second of physics steps
    walking = steps[:, column["turning"]] < 0.5
    index = np.clip((steps[:, column["phase"]] / 2.0 * PHASE_BINS).astype(int), 0, PHASE_BINS - 1)
    binned = np.full((PHASE_BINS, 3), np.nan)
    for k in np.unique(index[walking]):
        binned[k] = force[walking & (index == k)].mean(axis=0)
    final, extent = terminal_map(data["height_terrain_end"], None, data["terrain_lower"], data["path"] + data["env_origin"][:2])
    return {"force": binned, "final": final, "extent": extent}


def mean_runs(directory, mode, kind):
    if kind == "g1":
        runs = [load_g1(directory, mode, seed) for seed in SEEDS]
        return {
            "force": np.nanmean([r["force"] for r in runs], axis=0),
            "phase": (np.arange(PHASE_BINS) + 0.5) * 2.0 / PHASE_BINS,
            "final": np.mean([r["final"] for r in runs], axis=0),
            "extent": runs[0]["extent"],
        }
    runs = [load(directory, mode, seed) for seed in SEEDS]
    n = min(len(r["force"]) for r in runs)
    return {
        "force": np.mean([r["force"][:n] for r in runs], axis=0),
        "phase": np.arange(n) / runs[0]["lap_steps"],
        "final": np.mean([r["final"] for r in runs], axis=0),
        "extent": runs[0]["extent"],
    }


# ----------------------------------------------------------------------------- figure
fig = plt.figure(figsize=(WIDTH, 2.55))
outer = fig.add_gridspec(1, 2, width_ratios=[1.0, 1.04], left=0.068, right=0.94, top=0.885, bottom=0.125, wspace=0.135)

# left half: compute benchmark
left = outer[0].subgridspec(2, 2, wspace=0.50, hspace=0.80)
cost_axes = np.array([[fig.add_subplot(left[i, j]) for j in range(2)] for i in range(2)])
handles = cost.cost_rows_panels(cost_axes, COST_LOGS)
for axis in cost_axes[:, 0]:
    axis.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:g}k" if v >= 1000 else f"{v:g}"))
for axis in cost_axes.ravel():
    ticks = axis.get_xticks()
    axis.set_xticklabels([f"{v:g}" if i % 2 == 0 else "" for i, v in enumerate(ticks)])
    axis.grid(True, which="major", linestyle="--", linewidth=0.3, alpha=0.45)
    axis.tick_params(length=2, pad=1.5)
    axis.xaxis.labelpad = 1.0
    axis.yaxis.labelpad = 1.5
for axis, letter in zip(cost_axes.ravel(), "abcd"):
    axis.set_xlabel(f"({letter}) {axis.get_xlabel()}")
order = [name for name in ("full", "fixed", "dense", "stream", "stream_cache") if name in handles]
box = outer[0].get_position(fig)
fig.legend(
    [handles[name] for name in order],
    [cost.LABEL[name] for name in order],
    loc="lower center",
    bbox_to_anchor=(0.5 * (box.x0 + box.x1) - 0.012, 0.94),
    ncol=len(order),
    frameon=False,
    fontsize=5.6,
    handlelength=1.3,
    columnspacing=0.6,
    handletextpad=0.3,
    borderaxespad=0.0,
)

# right half: force and track against the phase of each trajectory
multi = len(TRAJECTORIES) > 1
right = outer[1].subgridspec(2, len(TRAJECTORIES), height_ratios=[3.0, 2.0], hspace=0.40, wspace=0.10 if multi else 0.25)
force_rows, map_axes, limits = [], [], [[], [], []]
for column, (title, directory, kind) in enumerate(TRAJECTORIES):
    full, stream = mean_runs(directory, "full", kind), mean_runs(directory, "stream_cache", kind)
    for run in (full, stream):
        run["phase"] = run["phase"] / 2.0  # 0 at the start, 1 at the end of the second pass
    forces = right[0, column].subgridspec(3, 1, hspace=0.28)
    rows = [fig.add_subplot(forces[k]) for k in range(3)]
    map_axis = fig.add_subplot(right[1, column])
    for k, (axis, name) in enumerate(zip(rows, ("x", "y", "z"))):
        # filled area without an outline, and the curve on top: where a phase bin is empty (in-place turn) the curve
        # breaks, as the streaming line does, and no edge is drawn down to zero
        axis.fill_between(full["phase"], 0.0, full["force"][:, k], facecolor=REFERENCE_FILL, edgecolor="none", linewidth=0, zorder=1)
        # streaming as the wider line below, full MPM as a thin dark line on top, so that both stay visible
        axis.plot(stream["phase"], stream["force"][:, k], color=STREAM, linewidth=1.3, zorder=2)
        axis.plot(full["phase"], full["force"][:, k], color=REFERENCE_LINE, linewidth=0.55, zorder=3)
        axis.axhline(0.0, color=REFERENCE_EDGE, linewidth=0.4)
        if column == 0:
            axis.set_ylabel(f"$F_{name}$ [N]")
        axis.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3, integer=True))
        settled = full["phase"] > 0.015  # the first moments hold the transient of the start
        both = np.concatenate([full["force"][settled, k], stream["force"][stream["phase"] > 0.015, k]])
        both = both[np.isfinite(both)]
        limits[k].append((min(both.min(), 0.0), max(both.max(), 0.0)))
        valid = np.isfinite(stream["force"][:, k]) & np.isfinite(full["force"][:, k])
        error = np.sqrt(np.mean((stream["force"][valid, k] - full["force"][valid, k]) ** 2))
        print(f"{title}: F{name} rms difference {error:6.1f} N, rms of full MPM {np.sqrt(np.mean(full['force'][valid, k] ** 2)):6.1f} N")
    difference = stream["final"] - full["final"]
    inside = np.isfinite(difference)
    print(f"{title}: height error at the end, rms {np.sqrt(np.mean(difference[inside] ** 2)):.2f} cm, largest {np.abs(difference[inside]).max():.2f} cm")
    x0, x1, y0, y1 = full["extent"]
    image = map_axis.imshow(difference.T, extent=(x0, x1, y0, y1), origin="lower", cmap="RdBu_r", vmin=-8.0, vmax=8.0, interpolation="nearest")
    map_axis.contour(
        np.linspace(x0, x1, difference.shape[0]), np.linspace(y0, y1, difference.shape[1]), inside.T.astype(float), levels=[0.5], colors="#9A9A9A", linewidths=0.4
    )
    xs, ys = np.nonzero(inside.any(axis=1))[0], np.nonzero(inside.any(axis=0))[0]
    map_axis.set_xlim(x0 + (xs[0] - 2) * CELL, x0 + (xs[-1] + 3) * CELL)
    map_axis.set_ylim(y0 + (ys[0] - 2) * CELL, y0 + (ys[-1] + 3) * CELL)
    map_axis.set_aspect("equal", anchor="C")
    map_axis.set_xlabel("x [m]" if multi else "(f) x [m]")
    if column == 0:
        map_axis.set_ylabel("y [m]")
    map_axis.tick_params(length=2, pad=1.0, labelsize=5 if multi else 6)
    if multi:  # few ticks, and a map that leaves room for the tick labels of its neighbour
        map_axis.locator_params(nbins=3)
        place = map_axis.get_position()
        map_axis.set_position([place.x0 + 0.012, place.y0, place.width - 0.012, place.height])
    map_axis.xaxis.labelpad = 1.0
    if not multi:
        rows[2].set_xlabel("(e) Phase")
    for axis in rows:
        axis.set_xlim(0.0, 1.0)
        axis.set_xticks([0.0, 0.5, 1.0] if multi else [0.0, 0.25, 0.5, 0.75, 1.0])
        axis.xaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%g"))
        axis.axvline(0.5, color=REFERENCE_EDGE, linewidth=0.4, linestyle=(0, (2, 2)))  # start of the second pass
        axis.tick_params(length=2, pad=1.5)
        axis.xaxis.labelpad = 1.0
        axis.yaxis.labelpad = 1.5
        axis.spines[["top", "right"]].set_visible(False)
    for axis in rows[:2]:
        axis.set_xticklabels([])
    rows[0].set_title(title, fontsize=7, pad=1.5)
    force_rows.append(rows)
    map_axes.append(map_axis)

# one force scale per row, with tick labels on the first column only
for k in range(3):
    low, high = min(l for l, _ in limits[k]), max(h for _, h in limits[k])
    for column, rows in enumerate(force_rows):
        rows[k].set_ylim(low - 0.12 * (high - low), high + 0.12 * (high - low))
        if column > 0:
            rows[k].set_yticklabels([])
fig.align_ylabels([rows[0] for rows in force_rows[:1]] + force_rows[0][1:])
fig.canvas.draw()
if multi:  # one "Phase" label for all columns
    first, final = force_rows[0][2].get_position(), force_rows[-1][2].get_position()
    fig.text(0.5 * (first.x0 + final.x1), first.y0 - 0.075, "Phase", ha="center", va="center", fontsize=7)
last = map_axes[-1].get_position()
bar_axis = fig.add_axes([last.x1 + 0.005, last.y0, 0.006, last.height])
bar = fig.colorbar(image, cax=bar_axis, ticks=[-8, 0, 8])
bar.ax.tick_params(labelsize=5, length=1.5, pad=1.0)
bar.set_label("height error [cm]", fontsize=5.5, labelpad=1.5)

box = outer[1].get_position(fig)
fig.legend(
    [
        (matplotlib.patches.Patch(facecolor=REFERENCE_FILL, edgecolor="none"), matplotlib.lines.Line2D([], [], color=REFERENCE_LINE, linewidth=0.9)),
        matplotlib.lines.Line2D([], [], color=STREAM, linewidth=1.3),
    ],
    ["Full MPM", "Streaming MPM"],
    loc="lower center",
    bbox_to_anchor=(0.5 * (box.x0 + box.x1), 0.94),
    ncol=2,
    frameon=False,
    handlelength=1.6,
    columnspacing=1.2,
    handletextpad=0.4,
    borderaxespad=0.0,
)
fig.savefig(OUT)
print("wrote", OUT)
