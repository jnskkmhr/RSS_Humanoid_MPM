"""Robot-task figure for H1 (two columns wide): few panels, one message each.

(a) Task 1, locomotion. Left: success rate under the forward command and velocity error under the lateral command,
    against the terrain slope and against the ground material. Right, under the lateral command: the sand around
    the foot on the softest material for each policy (top), and the roll of the foot on the side of travel and the
    speed of the stance foot against the ground material (bottom).
(b) Task 2, object transport: share of trials in which the object is transported, pelvis lead and peak forward
    force on a stance foot against the object mass.

Every number is read from the data file of the walking and transport evaluation; nothing is recomputed here. The
close-ups are drawn with the evaluation's own functions from its recorded frames. Read-only on the logs.

    python figures/h1_tasks.py <IsaacLab checkout with scripts/benchmarks/t3 and logs/t3> [preview.png] [alt]

The environment variables H1_DATA and H1_CLOSEUPS point the script at another folder of numbers and of close-up
frames, for a figure with another MPM policy.

Writes figures/h1_tasks.pdf. With "alt" it writes figures/h1_tasks_alt.pdf, in which two panels are replaced: the
stance-foot speed by the share of the sideways travel of the foot on the side of travel that is made against sand
force (with the RFT policy's value on its own training sand as a dashed line), and the peak foot force by the
forward force on a foot over the last third of its stance.
"""

import json
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(sys.argv[1]).expanduser()
sys.path.insert(0, str(ROOT / "scripts" / "benchmarks" / "t3"))
import paper_proposed as pp  # noqa: E402
from paper_proposed import pf, plt  # noqa: E402

import matplotlib.font_manager  # noqa: E402
import matplotlib.lines  # noqa: E402

DATA = Path(os.environ.get("H1_DATA", ROOT / "logs" / "t3" / "final_3" / "paper_h1_p20")).expanduser()
"""Folder with the figure's numbers: the one with the second MPM walking policy. H1_DATA selects another one
(logs/t3/final_3/paper_h1 holds the first MPM policy)."""
NUMBERS = DATA / "paper_h1_robot_tasks_slip.json"
CLOSEUPS = Path(os.environ.get("H1_CLOSEUPS", ROOT / "logs" / "t3" / "final_3" / "p20" / "lateral" / "closeup")).expanduser()
"""Folder with the three close-up frames, with the same MPM policy; H1_CLOSEUPS selects another one
(logs/t3/final_3/lateral/closeup for the first MPM policy)."""
ALT = len(sys.argv) > 3 and sys.argv[3] == "alt"
OUT = Path(__file__).with_name("h1_tasks_alt.pdf") if ALT else Path(__file__).with_suffix(".pdf")
TRAVEL = DATA / "leading_travel_against_force.json"
FEET = ROOT / "logs" / "t3" / "final_3" / "paper_h1" / "tow_foot_panels.json"
WIDTH, HEIGHT = 7.16, 1.9  # text width of the paper [in]
GROUNDS = ("rigid", "(3000, 0.90)", "(1800, 0.80)", "(682, 1.07)", "(1000, 0.70)", "(640, 0.73)")
"""Rigid ground, then the five sands from stiff to soft."""
MASSES = (2, 5, 8, 10, 15)
PALETTE = {"MJWarp": "#BD5D50", "RFT": "#20937D", "MPM": "#1B52A8"}
"""Muted red, green and blue; the proposed method is blue."""
POLICIES = [(label, name, PALETTE[name]) for label, name, _, _ in pf.PAPER_POLICIES]
COLOUR = {name: colour for _, name, colour in POLICIES}
GREY = "#555555"
VERDICT = {"MJWarp": ("sinks\ndeep", False), "RFT": ("rolls\nmuch", False), "MPM": ("rolls\nlittle", True)}
"""Two words beside each close-up, and whether the thumb beside them points up."""
THUMB = matplotlib.font_manager.FontProperties(fname="/usr/share/fonts/truetype/noto/NotoSansSymbols2-Regular.ttf")
"""A font with the two thumb signs as outlines (the text font has none)."""
THUMB_UP, THUMB_DOWN = "#2E8B57", "#C0392B"
VIEW_X, VIEW_Y = (-0.28, 0.28), (-0.33, 0.07)
"""Window of a close-up [m]: across the direction of travel, and height above the undisturbed sand surface."""

plt.rcParams.update(pf.FONT)
plt.rcParams.update({"axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5})
# Times-like text, as in the body of the paper (Liberation Serif has the metrics of Times New Roman), STIX for math
plt.rcParams.update({"font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "Nimbus Roman"], "mathtext.fontset": "stix"})
numbers = json.loads(NUMBERS.read_text())
walking, lateral, transport = numbers["a walking statistics"], numbers["b lateral curves"], numbers["c object transport"]


def style(axis, label=""):
    """The quantity of a panel is written on its y axis, as in the streaming figure."""
    axis.set_ylabel(label, labelpad=1.5)
    axis.grid(True, linestyle="--", linewidth=0.3, alpha=0.45)
    axis.tick_params(length=2, pad=1.5)
    axis.spines[["top", "right"]].set_visible(False)
    axis.xaxis.labelpad = 1.5


def curve(axis, xs, values, colour, band=None):
    points = [(x, v) for x, v in zip(xs, values) if v is not None]
    axis.plot(*zip(*points), color=colour, marker="o", markersize=1.5, linewidth=0.9, clip_on=False, zorder=3)
    if band is not None:
        rows = [(x, low, high) for x, low, high in zip(xs, *band) if low is not None]
        axis.fill_between(*zip(*rows), color=colour, alpha=0.15, linewidth=0, zorder=1)


def cells_curve(axis, xs, cells, colour):
    """Mean of each cell with a band of one standard deviation; a cell without data leaves a gap."""
    curve(
        axis, xs, [c[0] if c else None for c in cells], colour,
        ([c[0] - c[1] if c else None for c in cells], [c[0] + c[1] if c else None for c in cells]),
    )  # fmt: skip


def stiff_to_soft(axis, labels=True):
    """Ground axis without parameter values: rigid ground, then an arrow from stiff to soft sand."""
    axis.set_xlim(-0.35, len(GROUNDS) - 0.65)
    axis.set_xticks(range(len(GROUNDS)))
    if not labels:
        axis.set_xticklabels([])
        return
    axis.set_xticklabels(["rigid", "", "", "", "", "soft"], fontsize=5.5)
    axis.set_xticks([1.45], minor=True)  # the word "stiff" on the line of the tick labels, at the start of the sands
    axis.set_xticklabels(["stiff"], minor=True, fontsize=5.5)
    axis.tick_params(which="minor", length=0, pad=3.5)
    axis.annotate(
        "", xy=(4.5, -0.105), xytext=(2.3, -0.105), xycoords=("data", "axes fraction"), annotation_clip=False,
        arrowprops=dict(arrowstyle="-|>", color=GREY, linewidth=0.6, mutation_scale=5, shrinkA=0, shrinkB=0),
    )  # fmt: skip
    axis.set_xlabel("Ground material", labelpad=2.0)


def bracket(axis, x, high, low):
    """A bracket between two curves at one position: a line with a bar at each end, which keeps its shape however
    small the gap between the curves is."""
    axis.annotate("", xy=(x, low), xytext=(x, high), arrowprops=dict(arrowstyle="|-|,widthA=0.28,widthB=0.28", color=GREY, linewidth=0.6, mutation_scale=5, shrinkA=0, shrinkB=0))


figure = plt.figure(figsize=(WIDTH, HEIGHT))
TOP, BOTTOM = 0.775, 0.175
outer = figure.add_gridspec(1, 3, width_ratios=[1.95, 2.55, 2.0], left=0.072, right=0.985, bottom=BOTTOM, top=TOP, wspace=0.27)

# ----------------------------------------------------------------------------- (a) locomotion: performance
block = outer[0].subgridspec(2, 2, hspace=1.05, wspace=0.34)
axes = np.array([[figure.add_subplot(block[i, j]) for j in range(2)] for i in range(2)])
slopes = sorted(walking["MPM"]["slope"], key=float)
slope_x, ground_x = [float(k) for k in slopes], range(len(GROUNDS))
for _, name, colour in POLICIES:
    curve(axes[0, 0], slope_x, [walking[name]["slope"][k]["success_percent"] for k in slopes], colour)
    curve(axes[0, 1], ground_x, [walking[name]["material"][g]["success_percent"] for g in GROUNDS], colour)
    cells_curve(axes[1, 0], slope_x, [walking[name]["slope"][k]["lateral_error"] for k in slopes], colour)
    cells_curve(axes[1, 1], ground_x, [walking[name]["material"][g]["lateral_error"] for g in GROUNDS], colour)
for axis in axes.ravel():
    style(axis)
axes[0, 0].set_ylabel("Forward\nsuccess [%]", labelpad=1.5)
axes[1, 0].set_ylabel("Lateral vel.\nerror [m/s]", labelpad=1.5)
for axis in axes[0]:
    axis.set_ylim(-6, 106)
    axis.set_yticks([0, 50, 100])
axes[1, 0].set_ylim(0.0, 0.36)
axes[1, 0].set_yticks([0.0, 0.1, 0.2, 0.3])
axes[1, 1].set_ylim(0.0, 0.14)  # its own scale: the errors on level ground are a third of those on the steepest slopes
axes[1, 1].set_yticks([0.0, 0.05, 0.10])
axes[0, 1].set_yticklabels([])
for axis in axes[:, 0]:
    axis.set_xticks([-30, -15, 0, 15, 30])
    axis.set_xticklabels(["−30", "", "0", "", "30"])
for axis in axes[:, 0]:
    axis.set_xlabel("Terrain slope [deg]")
for axis in axes[:, 1]:
    stiff_to_soft(axis)
rft, mpm = (walking[name]["material"][GROUNDS[-1]]["lateral_error"][0] for name in ("RFT", "MPM"))
bracket(axes[1, 1], len(GROUNDS) - 1 + 0.16, rft, mpm)
axes[1, 1].text(len(GROUNDS) - 1 + 0.25, mpm - 0.008, f"{rft / mpm:.1f}$\\times$ lower", ha="right", va="top", fontsize=6, color=COLOUR["MPM"], fontweight="bold")
print(f"lateral error on the softest sand: RFT {rft:.3f}, MPM {mpm:.3f} m/s, ratio {rft / mpm:.2f}")

# ----------------------------------------------------------------------------- (a) locomotion: under the foot
block = outer[1].subgridspec(1, 2, width_ratios=[1.0, 1.0], wspace=0.85)
shots = block[0].subgridspec(3, 1, hspace=0.07)
shot_axes = []
for row, (label, name, colour) in enumerate(POLICIES):
    axis = figure.add_subplot(shots[row, 0])
    meta = json.loads((CLOSEUPS / f"{label}.json").read_text())
    with np.load(CLOSEUPS / f"{label}.npz") as archive:
        strip = pp.lateral_strip(meta, {key: archive[key] for key in archive.files})
    points = strip["points"]
    # height of the sand surface ahead of the foot, which no step has reached yet; every close-up is drawn relative
    # to it, so that the surface sits at the same height in the three pictures
    ahead = (points[:, 0] > 0.22) & (points[:, 0] < 0.35) & np.isfinite(strip["shift"])
    surface = np.percentile(points[ahead, 1], 97)
    print(f"{name}: sole centre {100 * -surface:+.1f} cm relative to the sand surface ahead of the foot")
    mappable = axis.scatter(points[:, 0], points[:, 1] - surface, c=np.abs(strip["shift"]), s=0.9, cmap="jet", vmin=0.0, vmax=10.0, linewidths=0, rasterized=True)
    pp.foot_drawing(axis, "front", (0.0, -surface), strip["across"], strip["up"])
    axis.set_xlim(*VIEW_X)
    axis.set_ylim(*VIEW_Y)
    axis.set_aspect("equal", adjustable="box", anchor="C")
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_color(colour)
        spine.set_linewidth(1.0)
    axis.text(
        0.03, 0.95, name, transform=axis.transAxes, ha="left", va="top", fontsize=6, color=colour, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.85), zorder=6,
    )  # fmt: skip
    shot_axes.append(axis)
shot_column = block[0].get_position(figure)

curves = block[1].subgridspec(2, 1, hspace=1.05)
roll_axis, speed_axis = figure.add_subplot(curves[0, 0]), figure.add_subplot(curves[1, 0])
SPEED = "weight_bearing_foot_speed_m_s [mean, std, runs]"
for _, name, colour in POLICIES:
    cells_curve(roll_axis, ground_x, [lateral[name]["roll_deg [mean, std, runs]"].get(g) for g in GROUNDS], colour)
    cells_curve(speed_axis, ground_x, [lateral[name][SPEED].get(g) for g in GROUNDS], colour)
style(roll_axis, "Foot roll\n[deg]")
roll_axis.axhline(0.0, color=GREY, linewidth=0.4, zorder=0)
roll_axis.set_yticks([-16, -8, 0, 8])
stiff_to_soft(roll_axis)
if ALT:
    travel = json.loads(TRAVEL.read_text())
    assert travel["grounds"][-1] == "RFT sand" and len(travel["grounds"]) == len(GROUNDS) + 1
    speed_axis.clear()
    for _, name, colour in POLICIES:
        cells = [[100.0 * row[0], 100.0 * row[1]] if standing > 0 else None for row, standing in zip(travel["share"][name][:-1], travel["standing"][name][:-1])]
        cells_curve(speed_axis, ground_x, cells, colour)
    own = 100.0 * travel["share"]["RFT"][-1][0]  # the RFT policy on RFT sand, the simulator it was trained in
    speed_axis.axhline(own, color=COLOUR["RFT"], linewidth=0.7, linestyle=(0, (3, 2)), zorder=2)
    speed_axis.plot([-0.2, 0.35], [93, 93], color=COLOUR["RFT"], linewidth=0.7, linestyle=(0, (3, 2)))
    speed_axis.text(0.5, 93, "RFT on RFT sand", fontsize=5, color=COLOUR["RFT"], ha="left", va="center")
    style(speed_axis, "Travel against\nsand [%]")
    speed_axis.set_ylim(-4, 108)
    speed_axis.set_yticks([0, 50, 100])
    stiff_to_soft(speed_axis)
    rft, mpm = (100.0 * travel["share"][name][len(GROUNDS) - 1][0] for name in ("RFT", "MPM"))
    bracket(speed_axis, len(GROUNDS) - 1 + 0.16, rft, mpm)
    speed_axis.text(len(GROUNDS) - 1 + 0.02, 0.5 * (rft + mpm) - 4, f"{rft / mpm:.1f}$\\times$\nlower", ha="right", va="center", fontsize=6, color=COLOUR["MPM"], fontweight="bold", linespacing=0.9)
    print(f"sideways travel against sand force on the softest sand: RFT {rft:.0f}%, MPM {mpm:.0f}%, ratio {rft / mpm:.2f}; RFT policy on RFT sand {own:.0f}%")
else:
    style(speed_axis, "Stance-foot\nvelocity [m/s]")
    speed_axis.set_ylim(0.0, 0.155)
    speed_axis.set_yticks([0.0, 0.05, 0.10, 0.15])
    stiff_to_soft(speed_axis)
    rft, mpm = (lateral[name][SPEED][GROUNDS[-1]][0] for name in ("RFT", "MPM"))
    bracket(speed_axis, len(GROUNDS) - 1 + 0.16, rft, mpm)
    speed_axis.text(len(GROUNDS) - 1 + 0.25, mpm - 0.010, f"{rft / mpm:.1f}$\\times$ lower", ha="right", va="top", fontsize=6, color=COLOUR["MPM"], fontweight="bold")
    print(f"stance-foot speed on the softest sand: RFT {rft:.3f}, MPM {mpm:.3f} m/s, ratio {rft / mpm:.2f}")
    

# ----------------------------------------------------------------------------- (b) object transport
block = outer[2].subgridspec(2, 2, hspace=1.05, wspace=0.86)
moved_axis = figure.add_subplot(block[0, :])
series_force = {}
lead_axis, force_axis = figure.add_subplot(block[1, 0]), figure.add_subplot(block[1, 1])
for _, name, colour in POLICIES:
    curve(moved_axis, MASSES, transport[name]["success_percent"], colour)
    late = json.loads(FEET.read_text())["policies"][name]["late_stance_force_N [mean, lowest sand, highest sand, sands]"]
    series_force[name] = late if ALT else transport[name]["pushoff_N [mean, lowest sand, highest sand, sands]"]
    series = (
        (lead_axis, transport[name]["pelvis_lead_cm [mean, lowest sand, highest sand, sands]"]),
        (force_axis, late if ALT else transport[name]["pushoff_N [mean, lowest sand, highest sand, sands]"]),
    )
    for axis, rows in series:
        curve(axis, MASSES, [row[0] for row in rows], colour, ([row[1] for row in rows], [row[2] for row in rows]))
style(moved_axis, "Object\ntransported [%]")
moved_axis.set_ylim(-6, 106)
moved_axis.set_yticks([0, 50, 100])
style(lead_axis, "Pelvis lead\n[cm]")
lead_axis.set_ylim(0, 24)
lead_axis.set_yticks([0, 10, 20])
style(force_axis, "Push-off\nforce [N]" if ALT else "Peak foot\nforce [N]")
force_axis.set_ylim(0, 80 if ALT else 178)
force_axis.set_yticks([0, 25, 50, 75] if ALT else [0, 50, 100, 150])
moved_axis.set_xticks(MASSES)
moved_axis.set_xlabel("Object mass [kg]")
# at the heaviest object: the MPM policy against the baseline nearest to it, as a ratio
final = {
    name: (transport[name]["pelvis_lead_cm [mean, lowest sand, highest sand, sands]"][-1][0], series_force[name][-1][0])
    for _, name, _ in POLICIES
}
for column, axis in enumerate((lead_axis, force_axis)):
    mpm = final["MPM"][column]
    base = max(final[name][column] for name in ("MJWarp", "RFT"))
    axis.set_xlim(1.2, 16.9)
    bracket(axis, 15.9, mpm, base)
    axis.text(0.04, 0.97, f"{mpm / base:.1f}$\\times$ higher", transform=axis.transAxes, ha="left", va="top", fontsize=6, color=COLOUR["MPM"], fontweight="bold")
    print(f"transport panel {column} at 15 kg: MPM {mpm:.1f}, nearest baseline {base:.1f}, ratio {mpm / base:.2f}")
for axis in (lead_axis, force_axis):
    axis.set_xticks(MASSES)
    axis.set_xticklabels(["2", "5", "8", "", "15"])
    axis.set_xlabel("Object mass [kg]")

# ----------------------------------------------------------------------------- close-ups: size and colour bar
# The column of close-ups runs from the top of the panels beside it down to the bottom of their x-axis labels, so
# the pictures are as large as the row allows: each a third of that height, as wide as its window then needs.
figure.canvas.draw()
renderer = figure.canvas.get_renderer()
low = figure.transFigure.inverted().transform_bbox(speed_axis.xaxis.get_label().get_window_extent(renderer)).y0
gap = 0.018
tall = (TOP - low - 2 * gap) / 3
wide = tall * HEIGHT / WIDTH * (VIEW_X[1] - VIEW_X[0]) / (VIEW_Y[1] - VIEW_Y[0])
for row, axis in enumerate(shot_axes):
    axis.set_position([shot_column.x0 + 0.016, low + (2 - row) * (tall + gap), wide, tall])
figure.canvas.draw()
upper, lower = shot_axes[0].get_position(), shot_axes[-1].get_position()
# colour bar on the left of the column, so that the right side is free for the verdicts
bar = figure.colorbar(mappable, cax=figure.add_axes([lower.x0 - 0.012, lower.y0, 0.006, upper.y1 - lower.y0]), ticks=[0, 5, 10])
bar.ax.yaxis.set_ticks_position("left")
bar.ax.yaxis.set_label_position("left")
bar.ax.tick_params(labelsize=5, length=1.5, pad=1.0)
bar.set_label("sand moved sideways [cm]", fontsize=5.5, labelpad=1.5)
# one verdict beside each close-up: what the picture shows, and a thumb, both red for a bad and green for a good one
for axis, (_, name, colour) in zip(shot_axes, POLICIES):
    box = axis.get_position()
    words, good = VERDICT[name]
    figure.text(box.x1 + 0.007, box.y0 + 0.66 * box.height, words, fontsize=6.5, ha="left", va="center", color=THUMB_UP if good else THUMB_DOWN, fontweight="bold", linespacing=0.9)
    figure.text(
        box.x1 + 0.011, box.y0 + 0.22 * box.height, "\U0001F44D" if good else "\U0001F44E", fontproperties=THUMB, fontsize=10,
        color=THUMB_UP if good else THUMB_DOWN, ha="left", va="center",
    )  # fmt: skip

# ----------------------------------------------------------------------------- legend, titles, separator
handles = [plt.Line2D([], [], color=colour, marker="o", markersize=2.2, linewidth=1.0, label=name) for _, name, colour in POLICIES]
figure.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.03), columnspacing=2.2, handlelength=1.8)
top = 0.875
HEADER = 9.0  # size of the three headers above the blocks [pt]
figure.text(axes[0, 0].get_position().x0 - 0.052, top, "Task1: Locomotion", fontsize=HEADER, ha="left", va="center")
figure.text(moved_axis.get_position().x0 - 0.052, top, "Task2: Object transport", fontsize=HEADER, ha="left", va="center")
first, final = shot_axes[0].get_position(), roll_axis.get_position()
figure.text(first.x0 - 0.050, top, "What differs under the foot in lateral walking?", fontsize=HEADER, ha="left", va="center", style="italic")
x = moved_axis.get_position().x0 - 0.064  # between the two tasks
figure.add_artist(matplotlib.lines.Line2D([x, x], [0.03, 0.91], color="#BBBBBB", linewidth=0.5))

figure.savefig(OUT, dpi=600)
print("wrote", OUT)
if len(sys.argv) > 2:
    figure.savefig(sys.argv[2], dpi=260)
