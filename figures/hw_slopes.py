"""Hardware figure (one column wide): the walking policy on the testbed at three slope angles.

Three photographs side by side, cropped to the robot and the sand, each labelled with its slope angle. The border
of a photograph is green or red (see BORDER).

    python figures/hw_slopes.py [preview.png]

Reads figures/mpm_{flat,10deg,20deg}_forward_walking.pdf (one photograph each, rendered with pdftoppm) and writes
figures/hw_slopes.pdf.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image

HERE = Path(__file__).parent

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Liberation Serif", "Nimbus Roman", "STIXGeneral"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

GREEN, RED = "#2E8B57", "#C0392B"  # the green and red of the other figures
PANELS = (
    ("mpm_flat_forward_walking.pdf", "0°", GREEN),
    ("mpm_10deg_forward_walking.pdf", "10°", GREEN),
    ("mpm_20deg_forward_walking.pdf", "20°", RED),
)
"""Photograph, label and border colour of each panel."""
CROP = (0.20, 0.15, 0.80, 0.90)
"""Part of each photograph that is shown: left, top, right, bottom, as fractions of its width and height."""
WIDTH = 3.48  # column width of the paper [in]
GAP = 0.05  # space between two panels [in]
BORDER = 1.6  # line width of the border [pt]
PIXELS = 900  # width of a panel in the figure [px]


def photograph(name: str) -> Image.Image:
    """The photograph of a one-page PDF, cropped to CROP and reduced to PIXELS in width."""
    with tempfile.TemporaryDirectory() as folder:
        stem = Path(folder) / "page"
        subprocess.run(["pdftoppm", "-r", "200", "-png", "-singlefile", str(HERE / name), str(stem)], check=True)
        image = Image.open(stem.with_suffix(".png")).convert("RGB")
    width, height = image.size
    left, top, right, bottom = CROP
    image = image.crop((round(left * width), round(top * height), round(right * width), round(bottom * height)))
    return image.resize((PIXELS, round(PIXELS * image.height / image.width)), Image.LANCZOS)


def main() -> None:
    images = [photograph(name) for name, _, _ in PANELS]
    inset = BORDER / 72.0 / 2.0  # half of the border lies outside the axes
    panel_width = (WIDTH - GAP * (len(PANELS) - 1) - 2 * inset) / len(PANELS)
    panel_height = panel_width * images[0].height / images[0].width
    height = panel_height + 2 * inset
    figure = plt.figure(figsize=(WIDTH, height))
    for index, (image, (_, label, color)) in enumerate(zip(images, PANELS)):
        ax = figure.add_axes(
            [(inset + index * (panel_width + GAP)) / WIDTH, inset / height, panel_width / WIDTH, panel_height / height]
        )
        ax.imshow(image, interpolation="lanczos")
        ax.set(xticks=[], yticks=[])
        for spine in ax.spines.values():
            spine.set(color=color, linewidth=BORDER)
        ax.text(
            0.04,
            0.95,
            label,
            transform=ax.transAxes,
            ha="left",
            va="top",
            fontsize=8.0,
            color="black",
            bbox={"boxstyle": "round,pad=0.18", "facecolor": "white", "edgecolor": "none", "alpha": 0.85},
        )
    figure.savefig(HERE / "hw_slopes.pdf", dpi=600)
    if len(sys.argv) > 1:
        figure.savefig(sys.argv[1], dpi=300)
    print(f"wrote {HERE / 'hw_slopes.pdf'}, {WIDTH:.2f} x {height:.2f} in")


if __name__ == "__main__":
    main()
