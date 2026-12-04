"""Extract the first trial per forward heading for the soil inset in overview.py."""

import argparse
import json
from pathlib import Path

import numpy as np


DATA = Path(__file__).resolve().with_suffix(".npz")
HEADINGS = ("northeast", "east", "southeast")
CHECKPOINT = "96f44521359ca24e08d2c6c758cd45a5d5b30cbf2646299bbd83f7f86b306fd4"


def extract(batch):
    report = json.loads((batch / "policy-evaluation.json").read_text())
    assert report["checkpoint_sha256"] == CHECKPOINT and report["population_error"] == 0
    rows = [next(i for i, case in enumerate(report["cases"]) if case["case"] == h) for h in HEADINGS]
    cases = [report["cases"][i] for i in rows]
    assert all(case["completion_with_measured_travel"] and not case["failed_or_reset_control"] for case in cases)
    steps = np.array([case["strict_completion_control"] for case in cases])
    with np.load(batch / "rollout.npz", allow_pickle=False) as trial:
        # Surface frame 0 is control 1; the pre-stroke surface is archived separately.
        delta = 1000 * (trial["surface"][steps - 1, rows] - trial["initial"][rows])
        np.testing.assert_allclose(trial["start"][rows], [case["start"] for case in cases], atol=1e-6)
        np.testing.assert_allclose(trial["end"][rows], [case["end"] for case in cases], atol=1e-6)
        np.savez_compressed(
            DATA, headings=HEADINGS, checkpoint=CHECKPOINT, completion_control=steps, tray=rows,
            x_mm=1000 * trial["cells"][0, :, 0], y_mm=1000 * trial["cells"][:, 0, 1],
            start_mm=1000 * trial["start"][rows], end_mm=1000 * trial["end"][rows], height_change_mm=delta,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=Path, required=True, help="Path to the near-tip-5901/batch-0 rollout.")
    extract(parser.parse_args().batch)
