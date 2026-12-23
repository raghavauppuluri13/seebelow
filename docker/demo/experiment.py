"""SeeBelow without the robot: released search and evaluation code on a simulated phantom.

  run_demo.py --controls   metric checks, flat-plate control and dense ceiling (no method run)
  run_demo.py              the above, then all trials, evaluation and the criterion

The authors' code does: mesh and ROI from the surface scan, the surface grid, random search,
Bayesian optimisation, and the F-score (scripts/eval_dataset.py, with the released crop
polygons). The phantom, probe and camera (phantom.py) are our stand-in.
"""
import argparse
import csv
import os
import runpy
import tempfile
from pathlib import Path

import numpy as np
import open3d as o3d
import yaml
from scipy.stats import wilcoxon

import phantom as ph
import seebelow.algorithms.bayesian_optimization as bo_module
import seebelow.utils.constants as sc
from seebelow.algorithms.gp import SquaredExpKernel, gp_posterior
from seebelow.algorithms.grid import SurfaceGridMap
from seebelow.algorithms.search import (ActiveSearchAlgos, ActiveSearchWithRandomInit,
                                        RandomSearch, SearchHistory)
from seebelow.utils.pcd_utils import mesh2roi, scan2mesh

ROOT = Path(__file__).resolve().parents[2]
TUMOR_DIR = Path(os.environ.get("SEEBELOW_TUMORS", "/opt/tumors"))
SEEDS = int(os.environ.get("SEEBELOW_SEEDS", "20"))
PALPATIONS = {"hemisphere": 50, "crescent": 80}  # Table I
PAPER = {  # Table I, mean F-score: (with contour following, without)
    ("hemisphere", "random"): (0.61, 0.48), ("hemisphere", "bo"): (0.57, 0.46),
    ("crescent", "random"): (0.94, 0.94), ("crescent", "bo"): (0.89, 0.90)}
# Regions used for the paper's trials (March 2024). For the hemisphere, constants.py defines
# this box first and then overwrites it with a smaller one; the values are copied from there.
ROI = {"hemisphere": np.array([
    [0.5494851054901664, 0.021066363604046116, 0.5827981199328817],
    [0.5495652615098048, 0.02104891589692932, -0.4204256386930405],
    [0.549627864241707, -0.01690763997263283, 0.582798791769309],
    [0.5190613538207638, 0.02095198908389557, 0.5827956911115523],
    [0.5192842685919428, -0.017039462199900175, -0.42042739567794263],
    [0.5192041125723044, -0.01702201449278338, 0.5827963629479797],
    [0.5191415098404022, 0.020934541376778772, -0.4204280675143699],
    [0.5497080202613454, -0.016925087679749626, -0.42042496685661324]]),
    "crescent": sc.ROI_CRESCENT_1}
APPROACH = 0.0018  # m/s, 45 mm in STEP_SLOW steps at 80 Hz
CRESCENT_TURNS = np.radians(np.arange(0, 360, 5))


def no_window(*_args, **_kwargs):
    """Replaces the blocking 3D windows of the evaluation script."""


def load_eval_script():
    o3d.visualization.draw_geometries = no_window
    return runpy.run_path(str(ROOT / "scripts" / "eval_dataset.py"), run_name="eval_dataset")


def textbook_posterior(x_s, x, y, kernel, noise_var=0.01):
    """Standard GP regression, for comparison with gp_posterior."""
    k = kernel.cov(x, noise_var=noise_var)
    k_s = kernel(x_s, x)
    solved = np.linalg.solve(k, k_s.T)
    mean = solved.T @ y
    var = kernel(x_s, x_s)[:, 0] - np.sum(k_s * solved.T, axis=1)
    return mean[:, None], np.maximum(var, 0)[:, None]


# ---------------------------------------------------------------- tumours and ground truth
def in_polygon(poly, xy):
    x, y = xy[:, 0], xy[:, 1]
    inside = np.zeros(len(xy), dtype=bool)
    for (x1, y1), (x2, y2) in zip(poly[:, :2], np.roll(poly[:, :2], -1, axis=0)):
        cross = (y1 > y) != (y2 > y)
        inside ^= cross & (x < (x2 - x1) * (y - y1) / (y2 - y1 + 1e-15) + x1)
    return inside


def load_tumor(name, polygon):
    """The authors' model with its flat side down, turned to fit their ground-truth polygon."""
    tri = ph.read_stl(TUMOR_DIR / f"{name}.stl")
    if name == "hemisphere":  # flat side at x = 0, dome towards +x
        tri = np.stack([tri[..., 1], tri[..., 2], tri[..., 0]], axis=-1)
    else:  # flat side at z = 0, dome towards -z
        tri = tri * np.array([1.0, -1.0, -1.0])
    corners = tri.reshape(-1, 3)
    tri = tri - np.append((corners[:, :2].min(0) + corners[:, :2].max(0)) / 2, 0)
    if name == "hemisphere":
        return tri
    best = (-1.0, tri)
    for turn in CRESCENT_TURNS:
        c, s = np.cos(turn), np.sin(turn)
        moved = tri @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
        flat = moved.reshape(-1, 3)
        moved = moved - np.append((flat[:, :2].min(0) + flat[:, :2].max(0)) / 2, 0)
        xy, area = ph.footprint(moved)
        crop = in_polygon(polygon, xy + ph.polygon_center(polygon))
        overlap = (area & crop).sum() / (area | crop).sum()
        if overlap > best[0]:
            best = (overlap, moved)
    return best[1]


def to_cloud(points):
    return o3d.geometry.PointCloud(o3d.utility.Vector3dVector(np.asarray(points)))


def setup(out, script):
    """Phantoms, the synthetic ground-truth scan, and the folders of the evaluation script."""
    sc.SEEBELOW_DATA_PATH = out / "data"
    sc.SEEBELOW_MESH_PATH = out / "meshes"
    sc.GT_PATH = sc.SEEBELOW_MESH_PATH / "gt.ply"
    for folder in (sc.SEEBELOW_DATA_PATH, sc.SEEBELOW_MESH_PATH):
        folder.mkdir(parents=True, exist_ok=True)
    names = script["main"].callback.__globals__
    for key in ("SEEBELOW_DATA_PATH", "SEEBELOW_MESH_PATH", "GT_PATH"):
        names[key] = getattr(sc, key)
    rng = np.random.default_rng(12345)
    shapes, truth = {}, None
    for name in PALPATIONS:
        tri = load_tumor(name, script["EVAL_CROP_GT"][name])
        # Camera and probe frames differ by several millimetres in the released polygons.
        shapes[name] = ph.Phantom(tri, ph.polygon_center(script["EVAL_CROP"][name]))
        seen = ph.Phantom(tri, ph.polygon_center(script["EVAL_CROP_GT"][name]))
        points = seen.scan(lambda xy, s=seen: s.sample(s.inner, xy), rng)
        near = np.abs(points[:, :2] - seen.center).max(axis=1) < 0.02
        truth = points[near] if truth is None else np.vstack([truth, points[near]])
    o3d.io.write_point_cloud(str(sc.GT_PATH), to_cloud(truth))
    return shapes


# ---------------------------------------------------------------- trials
def make_grid(shape, name, rng):
    """Surface scan -> mesh -> ROI -> grid with the authors' functions."""
    mesh = scan2mesh(to_cloud(shape.scan(shape.skin, rng)))
    roi = mesh2roi(mesh, bbox_pts=ROI[name])
    return roi, SurfaceGridMap(roi, grid_size=sc.PALP_CONST.grid_size)


def make_search(algo, grid):
    if algo == "random":
        return RandomSearch(grid)
    return ActiveSearchWithRandomInit(
        ActiveSearchAlgos.BO, grid, kernel_scale=sc.PALP_CONST.kernel_scale,
        random_sample_count=sc.PALP_CONST.random_sample_count)


class EveryCell:
    """Control: palpate each grid cell once."""

    def __init__(self, grid):
        self.grid = grid
        self.cells = [tuple(int(v) for v in s) for s in grid.vectorized_states[:, 0, :]]
        self.next_state = None

    def next(self):
        self.next_state = self.cells.pop(0)
        return self.grid.idx_to_pt(self.next_state)

    def update_outcome(self, value):
        self.grid.update(self.next_state, value)


def record(rows, points, normal, tip, stiffness, number, state, force=0.0, contact=0):
    row = np.zeros(1, dtype=sc.PALP_DTYPE)
    row["O_p_EE"], row["surf_normal"], row["palp_pt"] = tip, normal, points
    row["O_q_EE"] = (1.0, 0.0, 0.0, 0.0)  # tool axis down
    row["Fxyz"][0, 2], row["stiffness"] = force, stiffness
    row["palp_id"], row["palp_state"] = number, state
    row["using_force_control_flag"] = row["collect_points_flag"] = contact
    rows.append(row)


def run_trial(shape, name, algo, seed, count=None):
    """One trial; writes the same files as the authors' DatasetWriter. Returns its folder."""
    rng = np.random.default_rng([seed, list(PALPATIONS).index(name)])
    np.random.seed(seed)
    o3d.utility.random.seed(seed)
    roi, grid = make_grid(shape, name, rng)
    search = EveryCell(grid) if algo == "dense" else make_search(algo, grid)
    count = count or (len(search.cells) if algo == "dense" else PALPATIONS[name])
    history, rows, cloud = SearchHistory(), [], []
    for number in range(count):
        point, normal = search.next()
        if algo != "dense":
            history.add(*search.grid_estimate)
        track, force, stiffness = ph.palpate(shape, point, normal, rng)
        search.update_outcome(stiffness)
        above = point + sc.PALP_CONST.above_height * normal
        record(rows, point, normal, above, 0, number, sc.PalpateState.ABOVE)
        record(rows, point, normal, point, 0, number, sc.PalpateState.PALPATE)
        # The evaluation reads the first contact from the sample before the contact flag.
        before = track[0] + APPROACH / 50 * normal
        record(rows, point, normal, before, 0, number, sc.PalpateState.PALPATE)
        for tip in track:
            record(rows, point, normal, tip, stiffness, number, sc.PalpateState.PALPATE, force, 1)
        record(rows, point, normal, above, 0, number + 1, sc.PalpateState.RETURN)
        cloud.append(track)
    folder = sc.SEEBELOW_DATA_PATH / f"{name}_{algo}_dataset_{seed:02d}"
    folder.mkdir(parents=True, exist_ok=True)
    np.save(folder / "timeseries.npy", np.array(rows))
    if algo != "dense":
        history.save(folder)
    cloud = np.vstack(cloud)
    o3d.io.write_point_cloud(str(folder / "reconstruction.ply"), to_cloud(cloud))
    np.savetxt(folder / "reconstruction.txt", cloud, fmt="%1.8f")
    o3d.io.write_point_cloud(str(folder / "roi.ply"), roi)
    o3d.io.write_point_cloud(str(folder / "grid.ply"), grid.grid_pcd)
    (folder / "config.yml").write_text(yaml.dump({"tumor_type": name, "algo": algo}))
    np.save(folder / "visited.npy", grid.X_visited)
    return folder, coverage(shape, grid)


def coverage(shape, grid):
    """Search statistics that do not depend on the reconstruction."""
    cells = grid.vectorized_states[:, 0, :]
    where = np.array([grid.idx_to_pt(tuple(c))[0][:2] for c in cells])
    seen = {tuple(c) for c in grid.X_visited}
    visited = np.array([tuple(c) in seen for c in cells])
    tumor = shape.sample(shape.tumor_mask.astype(float), where) > 0.5
    steps = np.abs(np.diff(grid.X_visited[10:], axis=0)).max(axis=1)
    gap = np.linalg.norm(where[tumor][:, None] - where[visited][None], axis=-1).min(axis=1)
    return {"cells": len(cells), "tumor_cells": int(tumor.sum()),
            "tumor_visited": float(visited[tumor].mean()),
            "neighbour_steps": float((steps <= 1).mean()), "largest_gap_mm": 1000 * gap.max()}


def evaluate(script, folder, seed):
    """scripts/eval_dataset.py on one trial: (F with, F without contour following)."""
    o3d.utility.random.seed(seed)
    script["main"].main(["--dataset_path", folder.name, "--use_cached_bbox", "True",
                         "--use_cached_bbox_gt", "True"], standalone_mode=False)
    result = sc.SEEBELOW_MESH_PATH.parent / "eval" / f"eval_{folder.name}" / "f_score.yaml"
    scores = yaml.safe_load(result.read_text())
    return float(scores["f_score_with_CF"]), float(scores["f_score_without_CF"])


# ---------------------------------------------------------------- controls
def metric_checks(script):
    """The released F-score on shapes with a known answer."""
    score = script["compute_f_score"]
    mesh = o3d.geometry.TriangleMesh

    def plate(x, y):
        half = np.array([[-x, -y, 0], [x, -y, 0], [x, y, 0], [-x, y, 0]]) / 2
        return mesh(o3d.utility.Vector3dVector(half), o3d.utility.Vector3iVector(
            [[0, 1, 2], [0, 2, 3]]))

    def ball(radius):
        return mesh.create_sphere(radius, 60)

    moved = ball(0.010)
    moved.translate((0.02, 0.01, 0.0))
    checks = [("same sphere", ball(0.010), ball(0.010), 1.0),
              ("sphere moved by 22 mm (the script centres both)", ball(0.010), moved, 1.0),
              ("concentric spheres, 2 mm apart", ball(0.010), ball(0.012), 1.0),
              ("concentric spheres, 4 mm apart", ball(0.010), ball(0.014), 0.0),
              ("20x40 mm plate against 20x20 mm plate", plate(0.02, 0.04), plate(0.02, 0.02),
               2 * 0.65 / 1.65)]
    good = True
    for label, truth, other, expected in checks:
        got = score(truth, other)
        ok = abs(got - expected) <= 0.02
        good &= ok
        print(f"[metric] {label}: {got:.3f}, expected {expected:.3f} {'ok' if ok else 'BAD'}")
    return good


def flat_plate_control(script, shapes):
    """Score of 'no tumour at all': a level plate cut with the evaluation polygon."""
    found, rng = {}, np.random.default_rng(1)
    crop = script["mesh2polyroi"]
    for name in shapes:
        truth = script["scan2mesh"](o3d.io.read_point_cloud(str(sc.GT_PATH)))
        truth = crop(truth, script["EVAL_CROP_GT"][name], return_mesh=True)
        axis = np.arange(-0.03, 0.03, 0.001)
        gx, gy = np.meshgrid(axis, axis)
        flat = np.column_stack([gx.ravel(), gy.ravel(),
                                rng.normal(ph.MUSCLE_Z, ph.POS_NOISE, gx.size)])
        flat[:, :2] += shapes[name].center
        plate = script["scan2mesh"](to_cloud(flat), crop=False)
        plate = crop(plate, script["EVAL_CROP"][name], return_mesh=True)
        found[name] = np.mean([script["compute_f_score"](truth, plate) for _ in range(5)])
        print(f"[control] {name}: flat plate without any tumour, F = {found[name]:.3f}")
    return found


def gp_check():
    """Released gp_posterior against textbook GP regression on random data."""
    rng = np.random.default_rng(0)
    kernel = SquaredExpKernel(scale=sc.PALP_CONST.kernel_scale)
    cells = np.array([(i, j) for i in range(12) for j in range(15)])
    seen = rng.permutation(len(cells))[:20]
    y = rng.uniform(0.05, 0.2, len(seen))
    x_s = cells[:, None, :]
    mean, var = gp_posterior(x_s, cells[seen], y, kernel)
    mean_ref, var_ref = textbook_posterior(x_s, cells[seen], y, kernel)
    far = np.argmax(var_ref)
    print(f"[gp] variance at the 20 visited cells: released {var[seen].mean():.2f}, "
          f"textbook {var_ref[seen].mean():.3f}; at the least known cell: "
          f"released {var[far, 0]:.2f}, textbook {var_ref[far, 0]:.2f}")
    print(f"[gp] mean at the visited cells, rms error against the data: "
          f"released {np.sqrt(np.mean((mean[seen, 0] - y) ** 2)):.3f}, "
          f"textbook {np.sqrt(np.mean((mean_ref[seen, 0] - y) ** 2)):.3f}")


# ---------------------------------------------------------------- main
def report(scores, stats, writer):
    table = {}
    for (name, algo), values in scores.items():
        v = np.array(values)
        paper = PAPER.get((name, algo))
        row = {k: np.mean([s[k] for s in stats[name, algo]]) for k in stats[name, algo][0]}
        table[name, algo] = v
        note = f"paper {paper[0]:.2f} / {paper[1]:.2f}" if paper else "control or own variant"
        print(f"[demo] {name:10s} {algo:8s} n={len(v):2d} F with CF {v[:, 0].mean():.3f} "
              f"(sd {v[:, 0].std(ddof=1):.3f}, max {v[:, 0].max():.3f}), without CF "
              f"{v[:, 1].mean():.3f} (sd {v[:, 1].std(ddof=1):.3f}, max {v[:, 1].max():.3f}); "
              f"{note}; tumour cells visited {100 * row['tumor_visited']:.0f} %, steps to a "
              f"neighbour {100 * row['neighbour_steps']:.0f} %, largest gap "
              f"{row['largest_gap_mm']:.1f} mm")
        for seed, pair in enumerate(values):
            writer.writerow([name, algo, seed, *(f"{p:.4f}" for p in pair),
                             *(f"{x:.4f}" for x in stats[name, algo][seed].values())])
    return table


def criterion(table, metric_ok):
    """Fixed before the first run, see the replication log."""
    checks = [("C1 F-score code correct on known shapes", metric_ok)]
    for algo in ("random", "bo"):
        gain = table["hemisphere", algo][:, 0] - table["hemisphere", algo][:, 1]
        p = wilcoxon(gain, alternative="greater").pvalue if np.any(gain) else 1.0
        checks.append((f"C2 hemisphere, {algo}: contour following gains {gain.mean():+.3f} "
                       f"(needs >= +0.05, p = {p:.2g} < 0.05)", gain.mean() >= 0.05 and p < 0.05))
    for algo in ("random", "bo"):
        gain = np.diff(table["crescent", algo][:, ::-1], axis=1).mean()
        checks.append((f"C3 crescent, {algo}: contour following changes F by {gain:+.3f} "
                       "(needs |.| <= 0.05)", abs(gain) <= 0.05))
    for name in PALPATIONS:
        for col, label in enumerate(("with CF", "without CF")):
            diff = (table[name, "bo"] - table[name, "random"])[:, col].mean()
            checks.append((f"C4 {name}, {label}: BO minus random {diff:+.3f} (needs <= +0.02)",
                           diff <= 0.02))
    for text, ok in checks:
        print(f"[check] {'ok  ' if ok else 'FAIL'} {text}")
    return all(ok for _, ok in checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    out = Path(os.environ.get("SEEBELOW_OUT") or tempfile.mkdtemp(prefix="seebelow_"))
    script = load_eval_script()
    shapes = setup(out, script)
    metric_ok = metric_checks(script)
    gp_check()
    flat_plate_control(script, shapes)
    scores, stats = {}, {}
    plan = [("dense", 3)]
    if not args.controls:
        plan += [("random", SEEDS), ("bo", SEEDS), ("bofixed", SEEDS)]
    released = bo_module.gp_posterior
    for name, shape in shapes.items():
        for algo, seeds in plan:
            bo_module.gp_posterior = textbook_posterior if algo == "bofixed" else released
            for seed in range(seeds):
                folder, stat = run_trial(shape, name, algo, seed)
                scores.setdefault((name, algo), []).append(evaluate(script, folder, seed))
                stats.setdefault((name, algo), []).append(stat)
    with open(out / "scores.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        first = next(iter(stats.values()))[0]
        writer.writerow(["tumor", "algo", "seed", "f_with_cf", "f_without_cf", *first])
        table = report(scores, stats, writer)
    print("[demo] The phantom, probe and camera are simulated stand-ins: "
          "these numbers do not test the paper's Table I.")
    if args.controls:
        return 0
    passed = criterion(table, metric_ok)
    print(f"[demo] RESULT: {'PASS' if passed else 'FAIL'}")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
