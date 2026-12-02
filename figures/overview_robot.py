"""Robot inset of the overview figure: a Unitree G1 in a walking pose on a wavy sand slope, with contact forces.

Renders the robot with MuJoCo (side view, orthographic) and draws the terrain and the force arrows with matplotlib.

    MUJOCO_GL=egl python figures/overview_robot.py <path to unitree_g1/mjcf/g1_29dof.xml>

Writes figures/overview_robot.png, which figures/overview.py places in the "Robot" box.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon

OUT = Path(__file__).with_suffix(".png")
BOX_W, BOX_H = 1.85, 2.22  # inset size [cm], as in overview.py
TAN = "#C9B38C"
RED = "#D9534F"

# ----------------------------------------------------------------------------- pose: mid-step, walking uphill
POSE = {
    "left_hip_pitch_joint": -0.78,  # leading leg, flexed
    "left_knee_joint": 1.02,
    "left_ankle_pitch_joint": -0.46,
    "right_hip_pitch_joint": 0.24,  # trailing leg, extended
    "right_knee_joint": 0.14,
    "right_ankle_pitch_joint": -0.60,
    "waist_pitch_joint": 0.05,
    "left_shoulder_pitch_joint": 0.30,  # arms swing against the legs
    "right_shoulder_pitch_joint": -0.25,
    "left_shoulder_roll_joint": 0.18,
    "right_shoulder_roll_joint": -0.18,
    "left_elbow_joint": 0.75,
    "right_elbow_joint": 0.75,
}
BASE_PITCH = 0.06

model = mujoco.MjModel.from_xml_path(sys.argv[1])
data = mujoco.MjData(model)
mujoco.mj_resetData(model, data)
for name, value in POSE.items():
    joint = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
    data.qpos[model.jnt_qposadr[joint]] = value
data.qpos[3:7] = [np.cos(BASE_PITCH / 2), 0.0, np.sin(BASE_PITCH / 2), 0.0]
floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
if floor >= 0:
    model.geom_group[floor] = 5  # the model's floor plane is not drawn
mujoco.mj_forward(model, data)

# ----------------------------------------------------------------------------- render: side view, robot walks to the right
RES = 2000
model.vis.global_.offwidth = RES
model.vis.global_.offheight = RES
model.vis.headlight.ambient[:] = 0.32
model.vis.headlight.diffuse[:] = 0.72
model.vis.headlight.specular[:] = 0.15
centre = 0.5 * (data.xpos[1:].min(axis=0) + data.xpos[1:].max(axis=0))
EXTENT = 1.90  # metres seen across the image
camera = mujoco.MjvCamera()
camera.type = mujoco.mjtCamera.mjCAMERA_FREE
camera.lookat[:] = centre
camera.distance = 4.0
camera.azimuth = 90.0
camera.elevation = -3.0
camera.orthographic = 1
model.vis.global_.orthographic = 1
model.vis.global_.fovy = EXTENT

renderer = mujoco.Renderer(model, RES, RES)
options = mujoco.MjvOption()
options.geomgroup[:] = [1, 1, 1, 0, 0, 0]
renderer.update_scene(data, camera, options)
rgb = renderer.render().copy()
renderer.enable_segmentation_rendering()
renderer.update_scene(data, camera, options)
mask = renderer.render()[:, :, 0] >= 0
renderer.close()
# dark outline around the silhouette, so that the light robot reads on the white box
inner = mask.copy()
for shift in range(1, 5):
    for axis in (0, 1):
        for step in (shift, -shift):
            inner &= np.roll(mask, step, axis=axis)
rgb[mask & ~inner] = (70, 74, 80)
rgba = np.dstack([rgb, (mask * 255).astype(np.uint8)])


def to_image(point):
    """World point to image coordinates in metres (x to the right, y up), origin at the image centre."""
    elevation = np.radians(camera.elevation)
    right = np.array([1.0, 0.0, 0.0])
    up = np.array([0.0, np.sin(-elevation), np.cos(elevation)])
    offset = np.asarray(point) - centre
    return float(offset @ right), float(offset @ up)


def sole(side):
    """Point under the ankle of one foot, on the sole."""
    body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link")
    rotation = data.xmat[body].reshape(3, 3)
    return to_image(data.xpos[body] + rotation @ np.array([0.03, 0.0, -0.035]))


front, rear = sole("left"), sole("right")
print("front sole", front, "rear sole", rear, "slope between soles [deg]", np.degrees(np.arctan2(front[1] - rear[1], front[0] - rear[0])))

# ----------------------------------------------------------------------------- compose
scale = BOX_H / 1.50  # cm per metre: the robot fills most of the box height
fig = plt.figure(figsize=(BOX_W / 2.54, BOX_H / 2.54))
ax = fig.add_axes([0, 0, 1, 1])
half_w = BOX_W / scale / 2
mid_x = 0.5 * (front[0] + rear[0]) + 0.02
y_low = min(front[1], rear[1]) - 0.13
ax.set_xlim(mid_x - half_w, mid_x + half_w)
ax.set_ylim(y_low, y_low + BOX_H / scale)
ax.axis("off")


def ground(x):
    """Wavy slope through the two soles."""
    line = rear[1] + (x - rear[0]) * (front[1] - rear[1]) / (front[0] - rear[0])
    wave = 0.022 * np.sin((x - rear[0]) / (front[0] - rear[0]) * 2.0 * np.pi) + 0.012 * np.sin(x * 31.0 + 1.0)
    return line + wave + 0.018  # the feet sink a little


xs = np.linspace(mid_x - half_w, mid_x + half_w, 300)
terrain = np.column_stack([xs, ground(xs)])
polygon = np.vstack([terrain, [xs[-1], y_low - 1.0], [xs[0], y_low - 1.0]])
ax.add_patch(Polygon(polygon, closed=True, facecolor=TAN, edgecolor="none", zorder=1))
ax.imshow(rgba, extent=(-EXTENT / 2, EXTENT / 2, -EXTENT / 2, EXTENT / 2), zorder=2, interpolation="antialiased")
ax.add_patch(Polygon(polygon, closed=True, facecolor=TAN, edgecolor="none", alpha=0.72, zorder=3))
ax.plot(xs, ground(xs), color="#A8905F", lw=0.6, zorder=3.5)
for x0, y0 in (front, rear):
    ax.add_patch(
        FancyArrowPatch(
            (x0, y0 + 0.01),
            (x0 - 0.075, y0 + 0.30),
            arrowstyle="-|>",
            mutation_scale=6.5,
            color=RED,
            linewidth=1.1,
            zorder=4,
            shrinkA=0,
            shrinkB=0,
        )
    )
ax.set_xlim(mid_x - half_w, mid_x + half_w)
ax.set_ylim(y_low, y_low + BOX_H / scale)
fig.savefig(OUT, dpi=900)
print("wrote", OUT)
