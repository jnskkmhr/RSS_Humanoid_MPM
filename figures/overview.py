"""Fig. 1: overview of the framework (tasks, streaming MPM, particle solvers coupled to the robot, transfer).

Regenerate from the repository root:

    uv run --with matplotlib --with numpy --with pillow python figures/overview.py

Writes figures/overview.pdf (included by the paper). Pass a path to also write a PNG preview:
    ... figures/overview.py preview.png

The drawing is laid out in centimetres: one data unit is one centimetre at \\textwidth (18.2 cm).
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch, FancyBboxPatch, Polygon, Rectangle
from PIL import Image

HERE = Path(__file__).parent

# ----------------------------------------------------------------------------- style (Times, as in the paper text)
plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral"],  # TrueType first
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

W, H = 18.2, 6.85  # figure size [cm]
CM = 1.0 / 2.54

NAVY = "#1B4F72"  # simulated particle
LINE = "black"  # box borders, box titles, connecting arrows
GRAY = "#B9C2CB"  # inactive or unloaded particle
SAND = "#FAF6EE"  # tile fill
GRID = "#CFC8BA"  # tile lines
EDGE = "#8F897D"  # terrain outline
TRACK = "#E6D8BD"  # deformed track
CUR = "#D62728"  # tracked body, current
PREV = "#F4A582"  # tracked body, previous
GREEN = "#2E8B57"
GREEN_TINT = "#E1F0DE"
RED = "#C0392B"
VIOLET = "#7B5EA7"
VIOLET_TINT = "#EFEAF6"
INK = "#222222"
MUTED = "#6B665C"
PANEL = "#F4F7FA"  # box fill

FS = 6.8  # label font size [pt]
FS_SMALL = 6.2
FS_BOX = 8.0  # box titles
FS_TITLE = 9.6  # frame titles
BALLOON_TITLE = "Target profile"  # title of the balloon in the soil manipulation picture

fig = plt.figure(figsize=(W * CM, H * CM))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.set_aspect("equal")
ax.axis("off")


# ----------------------------------------------------------------------------- helpers
def lattice(x0, y0, w, h, nx, ny, rng, jitter=0.27):
    """Jittered lattice of particle positions inside a rectangle."""
    sx, sy = w / nx, h / ny
    gx = x0 + (np.arange(nx) + 0.5) * sx
    gy = y0 + (np.arange(ny) + 0.5) * sy
    X, Y = np.meshgrid(gx, gy)
    X = X + rng.uniform(-jitter, jitter, X.shape) * sx
    Y = Y + rng.uniform(-jitter, jitter, Y.shape) * sy
    return X.ravel(), Y.ravel()


def dots(x, y, r, color, z=4):
    if len(x) == 0:
        return
    ax.add_collection(
        PatchCollection([Circle((a, b), r) for a, b in zip(x, y)], facecolor=color, edgecolor="none", zorder=z)
    )


def rect(x, y, w, h, fc="none", ec="none", lw=0.6, ls="-", z=1, **kw):
    p = Rectangle((x, y), w, h, facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=z, **kw)
    ax.add_patch(p)
    return p


def box(x, y, w, h, fc="white", ec=LINE, lw=0.9, r=0.10, z=1):
    p = FancyBboxPatch(
        (x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z
    )
    ax.add_patch(p)
    return p


def arrow(p0, p1, color=INK, lw=0.9, rad=0.0, ls="-", z=6, scale=6.5, style="-|>"):
    a = FancyArrowPatch(
        p0,
        p1,
        arrowstyle=style,
        mutation_scale=scale,
        connectionstyle=f"arc3,rad={rad}",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=z,
        shrinkA=0,
        shrinkB=0,
    )
    ax.add_patch(a)
    return a


def text(x, y, s, size=FS, color=INK, ha="center", va="center", weight="normal", style="normal", z=8, **kw):
    return ax.text(
        x, y, s, fontsize=size, color=color, ha=ha, va=va, fontweight=weight, fontstyle=style, zorder=z, **kw
    )


def lw_cm(width_cm):
    """Line width in points for a stroke that is `width_cm` wide."""
    return width_cm / 2.54 * 72.0


def photo(name, x, y, w, h, label, shift=0.5):
    """Image cropped to the box (w, h); `shift` moves the crop window along the cropped axis (0 to 1)."""
    image = Image.open(HERE / name).convert("RGB")
    iw, ih = image.size
    if iw / ih > w / h:  # too wide: crop the sides
        cw = int(round(ih * w / h))
        left = int(round((iw - cw) * shift))
        image = image.crop((left, 0, left + cw, ih))
    else:  # too tall: crop top and bottom
        ch = int(round(iw * h / w))
        top = int(round((ih - ch) * shift))
        image = image.crop((0, top, iw, top + ch))
    pixels = int(w / 2.54 * 450)  # 450 dpi in print
    if image.size[0] > pixels:
        image = image.resize((pixels, int(round(pixels * h / w))), Image.LANCZOS)
    ax.imshow(np.asarray(image), extent=(x, x + w, y, y + h), zorder=2, interpolation="antialiased")
    rect(x, y, w, h, ec=LINE, lw=0.8, z=3)
    text(
        x + 0.10,
        y + h - 0.10,
        label,
        size=FS,
        color="white",
        ha="left",
        va="top",
        weight="bold",
        bbox=dict(boxstyle="round,pad=0.18", facecolor="black", edgecolor="none", alpha=0.55),
    )


def network(cx, cy, r=0.46):
    """Small policy-network icon."""
    ax.add_patch(Circle((cx, cy), r, facecolor="white", edgecolor=LINE, linewidth=1.0, zorder=5))
    layers = [
        [(-0.24, 0.13), (-0.24, -0.13)],
        [(0.0, 0.24), (0.0, 0.0), (0.0, -0.24)],
        [(0.24, 0.0)],
    ]
    colors = [["#5B8FD9", "#E8C547"], ["#7B5EA7", "#D9534F", "#5FB3B3"], ["#E8C547"]]
    for a, b in zip(layers[:-1], layers[1:]):
        for xa, ya in a:
            for xb, yb in b:
                ax.plot([cx + xa, cx + xb], [cy + ya, cy + yb], color=INK, lw=0.5, zorder=6)
    for layer, cols in zip(layers, colors):
        for (dx, dy), c in zip(layer, cols):
            ax.add_patch(Circle((cx + dx, cy + dy), 0.075, facecolor=c, edgecolor=INK, linewidth=0.5, zorder=7))


# ============================================================================= frames
FY0, FY1 = 0.10, 6.38
TRAIN_X0, TRAIN_X1 = 0.10, 12.85
ZERO_X0, ZERO_X1 = 13.15, 18.10
box(TRAIN_X0, FY0, TRAIN_X1 - TRAIN_X0, FY1 - FY0, fc="white", ec=LINE, lw=1.1, r=0.12, z=0)
box(ZERO_X0, FY0, ZERO_X1 - ZERO_X0, FY1 - FY0, fc="white", ec=LINE, lw=1.1, r=0.12, z=0)
text((TRAIN_X0 + TRAIN_X1) / 2, 6.62, "Simulation", size=FS_TITLE, weight="bold")
text((ZERO_X0 + ZERO_X1) / 2, 6.62, "Zero-shot transfer", size=FS_TITLE, weight="bold")

# ============================================================================= tasks
TX, TW = 0.25, 2.95
IMG_TOP = 5.92
TH, TGAP = 1.83, 0.09
text(TX + TW / 2, 6.15, "Tasks", size=FS_BOX, weight="bold", color=LINE)
tasks = [
    ("teaser_walk_sim.jpg", "Locomotion"),
    ("teaser_tow_sim.jpg", "Object transport"),
    ("teaser_manip_workspace.jpg", "Soil manipulation"),
]
for k, (name, label) in enumerate(tasks):
    photo(name, TX, IMG_TOP - (k + 1) * TH - k * TGAP, TW, TH, label)

# Measured surface height change in the first straight-ahead policy trial, in a balloon that points at the stroke
# on the bed.
manip_y = IMG_TOP - 3 * TH - 2 * TGAP
PAD, TITLE_H = 0.06, 0.25
MAP_W, MAP_H = 1.08, 1.08 * 0.96 / 1.12
BX, BY = TX + 0.08, manip_y + 0.08
BWID, BHGT = 1.29 + 2 * PAD, MAP_H + TITLE_H + 2 * PAD  # as wide as the title (1.29 cm)
tip = (TX + 0.585 * TW, manip_y + 0.257 * TH)  # left edge of the stroke on the bed
ty = BY + 0.42 * BHGT  # height at which the tail leaves the balloon
ax.add_patch(
    Polygon(
        [(BX + BWID, ty + 0.09), tip, (BX + BWID, ty - 0.09)],
        closed=False, facecolor="white", edgecolor=LINE, linewidth=0.7, joinstyle="miter", zorder=6.4,
    )
)
box(BX, BY, BWID, BHGT, fc="white", ec=LINE, lw=0.7, r=0.07, z=6.5)
ax.plot([BX + BWID] * 2, [ty - 0.075, ty + 0.075], color="white", lw=1.4, solid_capstyle="butt", zorder=6.6)
text(BX + BWID / 2, BY + BHGT - PAD - TITLE_H / 2 + 0.02, BALLOON_TITLE, size=FS_SMALL, weight="bold")
stroke_ax = ax.inset_axes([BX + (BWID - MAP_W) / 2, BY + PAD, MAP_W, MAP_H], transform=ax.transData, zorder=7)
with np.load(HERE / "franka_policy_strokes.npz", allow_pickle=False) as trials:
    forward = list(trials["headings"]).index("east")
    x, y = trials["x_mm"], trials["y_mm"]
    dx, dy = np.diff(x).mean(), np.diff(y).mean()
    cmap = LinearSegmentedColormap.from_list("sand height", ["#165382", "#83b9d4", "#faf9f6", "#e9a164", "#9b411d"])
    stroke_ax.imshow(
        trials["height_change_mm"][forward], origin="lower", interpolation="nearest", cmap=cmap, vmin=-20, vmax=20,
        extent=(x[0] - dx / 2, x[-1] + dx / 2, y[0] - dy / 2, y[-1] + dy / 2),
    )
stroke_ax.set(xlim=(456.25, 613.75), ylim=(-72.5, 62.5), aspect="equal", xticks=[], yticks=[])
for spine in stroke_ax.spines.values():
    spine.set(color="#77716a", linewidth=0.45)

# ============================================================================= streaming MPM
SX0, SX1 = 3.45, 12.70
SY0, SY1 = 3.02, 6.25
box(SX0, SY0, SX1 - SX0, SY1 - SY0, fc=PANEL, ec=LINE, lw=0.9, z=0.5)
text((SX0 + SX1) / 2 - 1.2, 6.02, "Streaming MPM", size=FS_BOX, weight="bold", color=LINE)
# legend
lx = 9.55
ax.add_patch(Circle((lx, 6.02), 0.06, facecolor=NAVY, edgecolor="none", zorder=7))
text(lx + 0.13, 6.02, "simulated particle", ha="left", size=FS_SMALL)
ax.add_patch(Circle((lx + 1.95, 6.02), 0.06, facecolor=GRAY, edgecolor="none", zorder=7))
text(lx + 2.08, 6.02, "skipped", ha="left", size=FS_SMALL)

PY0, PY1 = 3.62, 5.67  # drawings
Y_CAP = 3.27  # captions of the drawings

# --- (1) particle streaming with the tile cache
def elbow(points, color=LINE, lw=1.0, head=True, z=6):
    """Connector through the given corner points, with an arrow head on the last segment."""
    xs, ys = zip(*points)
    stop = -1 if head else None
    ax.plot(xs[:stop], ys[:stop], color=color, lw=lw, solid_capstyle="round", solid_joinstyle="miter", zorder=z)
    if head:
        arrow(points[-2], points[-1], color=color, lw=lw, z=z)


def track_gap(x, y, a, b, half):
    """True for the points that lie off the track between a and b."""
    d = np.asarray(b) - np.asarray(a)
    dist = np.abs(d[0] * (y - a[1]) - d[1] * (x - a[0])) / np.hypot(*d)
    return dist > half


u = 0.32
NC, NR = 7, 5
AX0, GY0 = 5.70, 4.12
rng = np.random.default_rng(3)
rect(AX0, GY0, NC * u, NR * u, fc=SAND, z=1)
rect(AX0 + 1 * u, GY0 + u, u, 3 * u, fc="#ECEAE6", z=1.2)  # leaving tiles
rect(AX0 + 4 * u, GY0 + u, u, 3 * u, fc=GREEN_TINT, z=1.2)  # entering tiles
for i in range(NC + 1):
    ax.plot([AX0 + i * u] * 2, [GY0, GY0 + NR * u], color=GRID, lw=0.45, zorder=2)
for j in range(NR + 1):
    ax.plot([AX0, AX0 + NC * u], [GY0 + j * u] * 2, color=GRID, lw=0.45, zorder=2)
rect(AX0, GY0, NC * u, NR * u, ec=EDGE, lw=0.7, z=3)
yc = GY0 + 2.5 * u
x_prev, x_cur = AX0 + 2.5 * u, AX0 + 3.5 * u
hw = 0.05
# track that the body makes now, and an earlier track that comes back with the entering tile
ax.plot([AX0 + 1 * u, x_cur], [yc, yc], color=TRACK, lw=lw_cm(2 * hw), solid_capstyle="butt", zorder=2.5)
old_a = (AX0 + 4 * u, GY0 + 2 * u + 0.28 * u)
old_b = (AX0 + 5 * u, GY0 + 2 * u + 0.72 * u)
ax.plot(*zip(old_a, old_b), color=TRACK, lw=lw_cm(2 * hw), solid_capstyle="butt", zorder=2.5)
px, py = lattice(AX0 + 1 * u, GY0 + u, 4 * u, 3 * u, 16, 12, rng)
keep = ~((np.abs(py - yc) < hw + 0.025) & (px < x_cur + 0.06))
in_old = (px > old_a[0]) & (py > GY0 + 2 * u) & (py < GY0 + 3 * u)
keep &= ~(in_old & ~track_gap(px, py, old_a, old_b, hw + 0.025))
px, py = px[keep], py[keep]
leaving = px < AX0 + 2 * u
dots(px[leaving], py[leaving], 0.025, GRAY)
dots(px[~leaving], py[~leaving], 0.025, NAVY)
rect(AX0 + 1 * u, GY0 + u, 3 * u, 3 * u, ec="#6E6E6E", lw=0.9, ls=(0, (3, 2)), z=5)
rect(AX0 + 2 * u, GY0 + u, 3 * u, 3 * u, ec="black", lw=1.3, z=5.5)
arrow((x_prev + 0.08, yc), (x_cur - 0.08, yc), lw=0.8, z=7, scale=4.5)
ax.add_patch(Circle((x_prev, yc), 0.065, facecolor=PREV, edgecolor="white", linewidth=0.5, zorder=7))
ax.add_patch(Circle((x_cur, yc), 0.065, facecolor=CUR, edgecolor="white", linewidth=0.5, zorder=7))
arrow(
    (AX0 + 1.5 * u, GY0 + 4 * u + 0.03),
    (AX0 + 4.5 * u, GY0 + 4 * u + 0.03),
    color=GREEN,
    lw=0.9,
    rad=-0.42,
    ls=(0, (3, 1.6)),
    z=7,
)
text(AX0 + 6.0 * u, GY0 + 4.5 * u, "recycle", color=GREEN, size=FS_SMALL)
text(AX0 + NC * u / 2, GY0 + 0.5 * u, "not simulated", color="#9A9488", style="italic", size=FS_SMALL)

# --- (2) tile cache: the state of a leaving tile is saved, and restored when the tile enters again
S = 0.95
LZX, RZX = 4.05, 8.60  # enlarged leaving tile (left) and re-entering tile (right)
ZY0 = yc - S / 2


def tile(x0, y0, s, seed, a, b, color, n=7, r=0.034):
    """Enlarged terrain tile with a track from a to b (in tile coordinates, 0 to 1)."""
    frame = rect(x0, y0, s, s, fc=SAND, ec="none", z=1)
    a = np.array([x0 + a[0] * s, y0 + a[1] * s])
    b = np.array([x0 + b[0] * s, y0 + b[1] * s])
    half = hw / u * s
    d = (b - a) / np.hypot(*(b - a))
    (line,) = ax.plot(
        [a[0] - 0.3 * d[0], b[0] + 0.3 * d[0]],
        [a[1] - 0.3 * d[1], b[1] + 0.3 * d[1]],
        color=TRACK,
        lw=lw_cm(2 * half),
        solid_capstyle="butt",
        zorder=2,
    )
    line.set_clip_path(frame)
    x, y = lattice(x0, y0, s, s, n, n, np.random.default_rng(seed))
    keep = track_gap(x, y, a, b, half + 0.03)
    dots(x[keep], y[keep], r, color)
    rect(x0, y0, s, s, ec="#4A4A4A", lw=0.9, z=5)


tile(LZX, ZY0, S, seed=11, a=(0.0, 0.5), b=(1.0, 0.5), color=GRAY)
tile(RZX, ZY0, S, seed=12, a=(0.0, 0.28), b=(1.0, 0.72), color=NAVY)
text(LZX + S / 2, ZY0 + S + 0.16, "leaving tile", size=FS_SMALL)
text(RZX + S / 2, ZY0 + S + 0.16, "re-entering tile", size=FS_SMALL)
# the two tiles in the pool that the enlarged tiles show
LEAD = "#8A8A8A"
rect(AX0 + 1 * u, GY0 + 2 * u, u, u, ec="#4A4A4A", lw=0.9, z=5.2)
rect(AX0 + 4 * u, GY0 + 2 * u, u, u, ec="#4A4A4A", lw=0.9, z=5.2)
for y_grid, y_zoom in ((GY0 + 3 * u, ZY0 + S), (GY0 + 2 * u, ZY0)):
    ax.plot([AX0 + 1 * u, LZX + S], [y_grid, y_zoom], color=LEAD, lw=0.5, zorder=4.5)
    ax.plot([AX0 + 5 * u, RZX], [y_grid, y_zoom], color=LEAD, lw=0.5, zorder=4.5)
# cache below the pool: save on the way out, restore on the way in
cs = 0.36
ym = 3.76
cx = AX0 + NC * u / 2 - cs / 2 - 0.045
for k in (2, 1, 0):
    box(cx + 0.09 * k, ym - cs / 2 - 0.09 + 0.09 * k, cs, cs, fc=VIOLET_TINT, ec=VIOLET, lw=0.8, r=0.05, z=5 - 0.1 * k)
ax.plot([cx + 0.05, cx + cs - 0.05], [ym - 0.13, ym + 0.03], color=VIOLET, lw=1.4, alpha=0.55, zorder=6)
elbow([(LZX + S / 2, ZY0 - 0.03), (LZX + S / 2, ym), (cx - 0.05, ym)], color=VIOLET)
elbow([(cx + cs + 0.23, ym), (RZX + S / 2, ym), (RZX + S / 2, ZY0 - 0.03)], color=VIOLET)
text((LZX + S / 2 + cx) / 2 + 0.05, ym + 0.14, "save tile state", size=FS_SMALL, color=VIOLET)
text((cx + cs + 0.23 + RZX + S / 2) / 2 - 0.05, ym + 0.14, "restore on revisit", size=FS_SMALL, color=VIOLET)
text(AX0 + NC * u / 2, Y_CAP, "Particle streaming with tile cache", weight="bold")

# --- (3) adaptive particle activation
P = 1.80
CX0 = 10.60
CY0 = PY0 + 0.12
rng = np.random.default_rng(8)
rect(CX0, CY0, P, P, fc=SAND, z=1)
bx, by = CX0 + P / 2, CY0 + P / 2
bw, bh = 0.30, 0.56
rw, rh = 1.28, 1.42
ex, ey = 0.50, 0.62
ax.add_patch(Ellipse((bx, by), 2 * ex, 2 * ey, facecolor=NAVY, edgecolor="none", alpha=0.10, zorder=1.5))
px, py = lattice(CX0, CY0, P, P, 15, 15, rng)
dx, dy = px - bx, py - by
norm = np.maximum(np.hypot(dx, dy), 1e-6)
push = 0.07 * np.exp(-((np.hypot(dx, dy) / 0.40) ** 2))
px, py = px + push * dx / norm, py + push * dy / norm
dx, dy = px - bx, py - by
under = (np.abs(dx) < bw / 2 + 0.04) & (np.abs(dy) < bh / 2 + 0.04)
px, py, dx, dy = px[~under], py[~under], dx[~under], dy[~under]
active = (np.abs(dx) < rw / 2) & (np.abs(dy) < rh / 2) & ((dx / ex) ** 2 + (dy / ey) ** 2 < 1.0)
dots(px[~active], py[~active], 0.036, GRAY)
dots(px[active], py[active], 0.036, NAVY)
rect(bx - rw / 2, by - rh / 2, rw, rh, ec=RED, lw=0.9, ls=(0, (3, 1.8)), z=5)
rect(CX0, CY0, P, P, ec="black", lw=1.3, z=6)
box(bx - bw / 2, by - bh / 2, bw, bh, fc="#D9D9D9", ec="#4A4A4A", lw=0.8, r=0.08, z=6.5)
ax.add_patch(Circle((bx, by), 0.07, facecolor=CUR, edgecolor="white", linewidth=0.5, zorder=7))
text(CX0 + P / 2, Y_CAP, "Adaptive activation", weight="bold")

# ============================================================================= particle solver, coupling, robot
BW = 1.95
MX = 3.60
RX, RY, RW, RH = 8.42, 0.25, 1.85, 2.39  # the top leaves room for the label above the box
MPM_Y, MPM_H = 0.50, RY + RH - 0.50  # its top is level with the robot box
box(MX, MPM_Y, BW, MPM_H, fc=PANEL)
text(MX + BW / 2, MPM_Y + MPM_H - 0.19, "MPM", size=FS_BOX, weight="bold", color=LINE)
arrow((MX + 0.76 * BW, SY0), (MX + 0.76 * BW, MPM_Y + MPM_H + 0.02), color=LINE, lw=1.0)  # right of the label above the box

# MPM cartoon: particles on a background grid
c, ncol, nrow = 0.27, 6, 5
gx0, gy0 = MX + (BW - ncol * c) / 2, MPM_Y + 0.20
rect(gx0, gy0, ncol * c, nrow * c, fc="white", z=2)
for i in range(ncol + 1):
    ax.plot([gx0 + i * c] * 2, [gy0, gy0 + nrow * c], color="#9AA5B1", lw=0.5, zorder=3)
for j in range(nrow + 1):
    ax.plot([gx0, gx0 + ncol * c], [gy0 + j * c] * 2, color="#9AA5B1", lw=0.5, zorder=3)
hx, hy = lattice(gx0, gy0, ncol * c, nrow * c, 24, 20, np.random.default_rng(2), jitter=0.33)
heap = gy0 + 0.20 + 0.95 * np.exp(-(((hx - (gx0 + ncol * c / 2)) / 0.46) ** 2))
dots(hx[hy < heap], hy[hy < heap], 0.027, NAVY, z=4)
for i in range(ncol + 1):
    for j in range(nrow + 1):
        rect(gx0 + i * c - 0.028, gy0 + j * c - 0.028, 0.056, 0.056, fc=INK, z=5)

# solver coupling, drawn as proxy coupling: the rigid-body solver of the robot (source) sends the pose of its proxy
# colliders to the particle solver (destination), which returns the contact force
yk = 1.64  # height of the coupling label, between the two arrows
SOURCE, DESTINATION = "#2E9C8A", "#2F7FC1"
arrow((RX - 0.06, yk + 0.50), (MX + BW + 0.06, yk + 0.50), color=DESTINATION, lw=1.3, rad=0.36, scale=8.0)
arrow((MX + BW + 0.06, yk - 0.50), (RX - 0.06, yk - 0.50), color=SOURCE, lw=1.3, rad=0.36, scale=8.0)
kx = (MX + BW + RX) / 2
text(kx, yk + 1.13, r"$q_{\mathrm{proxy}}$", size=8.5, color=DESTINATION)
text(kx, yk - 1.13, r"$f_{\mathrm{contact}}$", size=8.5, color=SOURCE)
text(kx, yk, "Solver\ncoupling", size=FS_BOX, weight="bold", color=LINE, linespacing=1.0)
text(MX + 0.04, (MPM_Y + MPM_H + SY0) / 2, "Destination", size=6.0, color=DESTINATION, ha="left", weight="bold")
text(RX + RW / 2, (RY + RH + SY0) / 2, "Source", size=6.0, color=SOURCE, weight="bold")

# robot (figures/overview_robot.png, rendered by figures/overview_robot.py)
robot_box = box(RX, RY, RW, RH, fc="white")
robot_image = Image.open(HERE / "overview_robot.png").convert("RGB")
robot_h = RW * robot_image.size[1] / robot_image.size[0]
shown = ax.imshow(np.asarray(robot_image), extent=(RX, RX + RW, RY - 0.06, RY - 0.06 + robot_h), zorder=2, interpolation="antialiased")
shown.set_clip_path(robot_box)
ax.set_xlim(0, W)
ax.set_ylim(0, H)
box(RX, RY, RW, RH, fc="none", z=7)
text(RX + RW / 2, RY + RH - 0.20, "Robot", size=FS_BOX, weight="bold", color=LINE)

# ============================================================================= actor and critic
NX = 11.02
ACTOR_Y, CRITIC_Y, NR_ = 2.00, 0.76, 0.42
for cy, symbol, role in ((ACTOR_Y, r"$\pi^{\mathrm{MPM}}$", "actor"), (CRITIC_Y, r"$V^{\mathrm{MPM}}$", "critic")):
    arrow((RX + RW + 0.03, cy), (NX - NR_ - 0.02, cy), color=LINE, lw=1.0)
    network(NX, cy, r=NR_)
    text(NX + 0.50, cy + 0.10, symbol, size=8.5, ha="left")
    text(NX + 0.52, cy - 0.20, role, size=FS_SMALL, color=LINE, ha="left")
arrow((NX, CRITIC_Y + NR_ + 0.03), (NX, ACTOR_Y - NR_ - 0.03), color=LINE, lw=1.0)  # the critic guides the actor
arrow((NX + 1.30, ACTOR_Y), (ZERO_X0 + 0.02, ACTOR_Y), color=LINE, lw=1.0)  # only the actor is deployed
text(NX, ACTOR_Y + NR_ + 0.20, "RL", size=FS_BOX, weight="bold", color=LINE)

# ============================================================================= zero-shot transfer
ZX, ZW = ZERO_X0 + 0.15, ZERO_X1 - ZERO_X0 - 0.30
DUNE_H = 2.14
photo("dune_field.jpg", ZX, 0.25, ZW, DUNE_H, "Stage 2: Outdoor dune field")
photo("teaser_hw.jpg", ZX, 0.25 + DUNE_H + TGAP, ZW, 6.23 - (0.25 + DUNE_H + TGAP), "Stage 1: Indoor granular slope (0\u00b0~20\u00b0)")

# ----------------------------------------------------------------------------- output
out = Path(__file__).with_suffix(".pdf")
fig.savefig(out, dpi=450)
print("wrote", out)
if len(sys.argv) > 1:
    fig.savefig(sys.argv[1], dpi=200)
    print("wrote", sys.argv[1])
