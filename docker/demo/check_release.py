"""Separate checks of the released code; needs the folder of a finished run in SEEBELOW_OUT.

  python docker/demo/run_demo.py --script check_release.py
"""
import os
import tempfile
import traceback
from pathlib import Path

import numpy as np

import experiment as ex
import seebelow.utils.constants as sc
from seebelow.algorithms.grid import SurfaceGridMap
from seebelow.algorithms.search import RandomSearch
from seebelow.utils.pcd_utils import mesh2roi, scan2mesh


def regions(script, shapes):
    """Do the active regions in constants.py cover the evaluation polygons?"""
    for name, box in (("hemisphere", sc.ROI_HEMISPHERE), ("crescent", sc.ROI_CRESCENT)):
        rng = np.random.default_rng(0)
        mesh = scan2mesh(ex.to_cloud(shapes[name].scan(shapes[name].skin, rng)))
        roi = mesh2roi(mesh, bbox_pts=box)
        points = np.asarray(roi.points)
        inside = ex.in_polygon(script["EVAL_CROP"][name], points)
        print(f"[release] {name}: active ROI x {points[:, 0].min():.3f}..{points[:, 0].max():.3f}"
              f", y {points[:, 1].min():.3f}..{points[:, 1].max():.3f}; "
              f"{100 * inside.mean():.0f} % of it is inside the evaluation polygon")
        grid = SurfaceGridMap(roi, grid_size=sc.PALP_CONST.grid_size)
        search, done = RandomSearch(grid), 0
        try:
            for done in range(ex.PALPATIONS[name]):
                search.next()
                search.update_outcome(0.1)
            done += 1
            stop = "no error"
        except ValueError as error:
            stop = f"ValueError: {error}"
        print(f"[release] {name}: {len(grid.grid_idx2cell_idx)} cells, {done} of "
              f"{ex.PALPATIONS[name]} random palpations possible ({stop})")


def all_trials(script, *extra):
    """scripts/eval_dataset.py on all trials of the run at once."""
    label = " ".join(["eval_dataset.py --use_glob True", *extra])
    try:
        script["main"].main(["--use_glob", "True", "--use_cached_bbox", "True",
                             "--use_cached_bbox_gt", "True", *extra], standalone_mode=False)
        print(f"[release] {label} finished")
    except (IndexError, NameError):
        print(f"[release] {label} stops:",
              " | ".join(traceback.format_exc().strip().splitlines()[-3:]))


def main():
    out = Path(os.environ["SEEBELOW_OUT"])
    script = ex.load_eval_script()
    with tempfile.TemporaryDirectory() as scratch:
        shapes = ex.setup(Path(scratch), script)
        regions(script, shapes)
    ex.setup(out, script)
    all_trials(script)
    all_trials(script, "--combine", "True")


if __name__ == "__main__":
    main()
